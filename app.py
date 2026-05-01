from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from PIL import Image
import requests
import logging
import os
import base64
import sqlite3
import time
import json
import re
from datetime import datetime
import torch
from pydub import AudioSegment
import numpy as np
import uuid
import ssl

# ===================== 新增：全局修复 HuggingFace SSL 网络报错 =====================
# 1. 禁用SSL证书校验，解决 UNEXPECTED_EOF_WHILE_READING
ssl._create_default_https_context = ssl._create_unverified_context
# 2. 强制使用国内hf镜像源，彻底解决域名无法访问
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 3. 扩容模型下载超时、重试次数
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_MAX_RETRIES"] = "10"

# 延迟导入TTS模型（必须放在环境变量配置之后，优先级最高）
from qwen_tts import Qwen3TTSModel

# 兼容旧版 Pillow
try:
    from PIL.Image import Resampling
    Resampling = Resampling
except ImportError:
    from PIL.Image import Image
    Resampling = Image

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 全局配置
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['DATABASE'] = 'german_sentence.db'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Ollama配置
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:latest"
AI_TIMEOUT = 300

# 自动创建文件夹
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs("templates", exist_ok=True)

# TTS全局配置：全部可用音色列表 + 默认音色
TTS_SPEAKERS = ['aiden', 'dylan', 'eric', 'ono_anna', 'ryan', 'serena', 'sohee', 'uncle_fu', 'vivian']
DEFAULT_SPEAKER = "uncle_fu"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
TTS_MODEL = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device_map=DEVICE,
    dtype=torch.float32
)

# ====================== 数据库工具函数（无损新增audio_name字段） ======================
def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    # 建表语句新增audio_name，默认空字符串，无损兼容旧数据
    c.execute('''
        CREATE TABLE IF NOT EXISTS german_sentence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            german_sentence TEXT NOT NULL,
            chinese_meaning TEXT NOT NULL,
            image_name TEXT NOT NULL,
            create_time TEXT NOT NULL,
            audio_name TEXT DEFAULT "",
            UNIQUE(german_sentence)
        )
    ''')
    # 兼容旧数据库：单独新增字段，防止已存在表报错
    try:
        c.execute("ALTER TABLE german_sentence ADD COLUMN audio_name TEXT DEFAULT ''")
        logger.info("数据库无损新增 audio_name 语音字段成功")
    except sqlite3.OperationalError:
        logger.info("audio_name 字段已存在，无需重复创建")
    conn.commit()
    conn.close()

def sentence_exists(german_text):
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute("SELECT id FROM german_sentence WHERE german_sentence = ?", (german_text.strip(),))
    res = c.fetchone()
    conn.close()
    return res is not None

def insert_sentence(german, chinese, img_name):
    if sentence_exists(german):
        logger.info(f"句子已存在，跳过入库：{german}")
        return False
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 新增数据默认语音为空
    c.execute(
        "INSERT INTO german_sentence(german_sentence, chinese_meaning, image_name, create_time, audio_name) VALUES (?,?,?,?,?)",
        (german.strip(), chinese.strip(), img_name, now, "")
    )
    conn.commit()
    conn.close()
    logger.info(f"新句子入库成功: {german}")
    return True

def get_all_sentences():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute("SELECT * FROM german_sentence ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    data = []
    for row in rows:
        # 兼容旧数据库字段长度，修复刷新不识别语音BUG
        audio_name = row[5] if len(row) > 5 and row[5] is not None else ""
        data.append({
            "id": row[0],
            "german_sentence": row[1],
            "chinese_meaning": row[2],
            "image_name": row[3],
            "create_time": row[4],
            "audio_name": audio_name.strip()
        })
    return data

def update_sentence_by_id(sid, german, chinese):
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute(
        "UPDATE german_sentence SET german_sentence=?, chinese_meaning=? WHERE id=?",
        (german.strip(), chinese.strip(), sid)
    )
    conn.commit()
    conn.close()
    return True

# 新增：更新句子语音文件名
def update_sentence_audio(sid, audio_name):
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute("UPDATE german_sentence SET audio_name=? WHERE id=?", (audio_name, sid))
    conn.commit()
    conn.close()
    return True

# 初始化数据库
init_db()

# ====================== TTS语音生成工具函数（支持自定义音色） ======================
def generate_german_tts(text: str, speaker: str) -> str:
    """生成德语语音，支持自定义音色，返回mp3文件名"""
    # 校验音色合法性
    if speaker not in TTS_SPEAKERS:
        speaker = DEFAULT_SPEAKER
    wavs, sr = TTS_MODEL.generate_custom_voice(
        text=text,
        language="German",
        speaker=speaker
    )
    audio_float = wavs[0]
    # 音频格式标准化转换
    audio_int16 = (np.clip(audio_float, -1, 1) * 32767).astype(np.int16)
    audio_segment = AudioSegment(
        audio_int16.tobytes(),
        frame_rate=sr,
        sample_width=2,
        channels=1
    )
    # 生成唯一音频文件，存储至uploads
    audio_filename = f"{uuid.uuid4().hex}_german.mp3"
    audio_save_path = os.path.join(app.config["UPLOAD_FOLDER"], audio_filename)
    audio_segment.export(audio_save_path, format="mp3", bitrate="192k")
    logger.info(f"语音生成成功，音色：{speaker}，文件：{audio_filename}")
    return audio_filename

# ====================== AI识别核心函数 ======================
AI_PROMPT = """
你现在是专业德语图片识别翻译工具。
识别图片中的德语句子，修正语法、拼写错误。
严格只返回JSON，不要解释、不要备注、不要换行、不要markdown。
格式固定：
{"german":"标准德语句子","chinese":"对应的中文翻译"}
"""

def image_to_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception as e:
        logger.error(f"图片转码失败: {e}")
        return None

def ollama_recognize(img_path):
    b64 = image_to_base64(img_path)
    if not b64:
        return None, None, "图片读取失败"

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {
                "role": "user",
                "content": AI_PROMPT,
                "images": [b64]
            }
        ]
    }

    try:
        res = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=AI_TIMEOUT)
    except Exception as e:
        return None, None, f"模型请求失败: {str(e)}"

    if res.status_code != 200:
        return None, None, f"模型响应异常{res.status_code}"

    resp_json = res.json()
    raw = resp_json.get("message", {}).get("content", "")

    # 极致容错正则，解决 char0 报错
    pattern = r'\{[\s\S]*?"german"[\s\S]*?"chinese"[\s\S]*?\}'
    match = re.search(pattern, raw)
    if not match:
        logger.error(f"模型返回非法JSON: {raw}")
        return None, None, "模型返回格式错误"

    try:
        data = json.loads(match.group())
        ger = data.get("german", "").strip()
        chn = data.get("chinese", "").strip()
        if not ger:
            return None, None, "未识别到德语句子"
        return ger, chn, None
    except Exception as e:
        return None, None, f"解析失败: {str(e)}"

# ====================== 接口路由（保留全部原有接口，新增语音接口） ======================
@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("file")
    if not files:
        return jsonify({"error": "无文件"}), 400

    results = []
    logger.info(f"开始批量处理图片，共{len(files)}张")

    for file in files:
        origin_name = file.filename
        suffix = origin_name.split(".")[-1]
        # 磁盘生成唯一文件名
        save_name = f"{int(time.time()*1000)}.{suffix}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], save_name)
        file.save(save_path)

        # 压缩图片
        try:
            with Image.open(save_path) as img:
                img.thumbnail((720, 720), Resampling.LANCZOS)
                img.save(save_path, quality=80)
        except Exception as e:
            logger.warning(f"图片压缩失败: {e}")

        # AI识别
        ger, chn, err = ollama_recognize(save_path)
        if err:
            logger.error(f"图片处理异常 {origin_name}: {err}")
            results.append({
                "original_name": origin_name,
                "result": "",
                "chinese": "",
                "error": err
            })
            continue

        # 【核心修复！！！入库存储磁盘真实文件名 save_name，不再存原图名】
        insert_sentence(ger, chn, save_name)
        results.append({
            "original_name": origin_name,
            "result": ger,
            "chinese": chn,
            "error": None
        })

    success_cnt = sum(1 for item in results if not item["error"])
    error_cnt = len(results) - success_cnt

    return jsonify({
        "uploaded_count": len(results),
        "success_count": success_cnt,
        "error_count": error_cnt,
        "results": results,
        "error": None
    })

# 单张图片重试识别
@app.route("/retry-image", methods=["POST"])
def retry_image():
    js = request.json
    filename = js.get("filename", "")
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(path):
        return jsonify({"error": "文件不存在"}), 404

    ger, chn, err = ollama_recognize(path)
    if err:
        return jsonify({"error": err}), 400

    insert_sentence(ger, chn, filename)
    return jsonify({
        "result": ger,
        "chinese": chn,
        "error": None
    })

# 句子浏览页面路由（传递音色列表到前端）
@app.route("/sentence-list")
def sentence_list():
    sentences = get_all_sentences()
    return render_template("sentence_list.html", sentences=sentences, speaker_list=TTS_SPEAKERS, default_speaker=DEFAULT_SPEAKER)

# 重新AI生成并更新数据库
@app.route("/regenerate-sentence", methods=["POST"])
def regenerate_sentence():
    js = request.json
    sid = js.get("id")
    img_name = js.get("image_name")
    if not sid or not img_name:
        return jsonify({"error": "参数缺失"}), 400

    path = os.path.join(app.config["UPLOAD_FOLDER"], img_name)
    if not os.path.exists(path):
        return jsonify({"error": "原图不存在"}), 404

    ger, chn, err = ollama_recognize(path)
    if err:
        return jsonify({"error": err}), 400

    update_sentence_by_id(sid, ger, chn)
    return jsonify({
        "id": sid,
        "german": ger,
        "chinese": chn,
        "error": None
    })

# 新增接口：首次生成德语语音（接收前端选择的音色）
@app.route("/generate-audio", methods=["POST"])
def generate_audio():
    data = request.get_json()
    sentence_id = data.get("id")
    sentence_text = data.get("sentence", "").strip()
    speaker = data.get("speaker", DEFAULT_SPEAKER)
    if not sentence_id or not sentence_text:
        return jsonify({"error": "参数缺失"}), 400

    try:
        audio_name = generate_german_tts(sentence_text, speaker)
        update_sentence_audio(sentence_id, audio_name)
        return jsonify({"audio_name": audio_name})
    except Exception as e:
        logger.error(f"语音生成失败：{str(e)}")
        return jsonify({"error": f"语音生成失败：{str(e)}"}), 500

# 新增接口：重新生成语音（删除旧文件+更新数据库）
@app.route("/regenerate-audio", methods=["POST"])
def regenerate_audio():
    data = request.get_json()
    sentence_id = data.get("id")
    sentence_text = data.get("sentence", "").strip()
    old_audio_name = data.get("old_audio", "").strip()
    speaker = data.get("speaker", DEFAULT_SPEAKER)

    if not sentence_id or not sentence_text:
        return jsonify({"error": "参数缺失"}), 400

    # 删除服务器旧语音文件
    if old_audio_name:
        old_path = os.path.join(app.config["UPLOAD_FOLDER"], old_audio_name)
        if os.path.exists(old_path):
            os.remove(old_path)
            logger.info(f"删除旧语音文件：{old_audio_name}")

    try:
        new_audio_name = generate_german_tts(sentence_text, speaker)
        update_sentence_audio(sentence_id, new_audio_name)
        return jsonify({"audio_name": new_audio_name})
    except Exception as e:
        logger.error(f"语音重生成失败：{str(e)}")
        return jsonify({"error": f"语音重生成失败：{str(e)}"}), 500

# 修复路由语法错误（去掉转义字符）
@app.route('/uploads/<filename>')
def upload_static(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# 健康检测
@app.route("/health")
def health():
    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        return jsonify({"status": "healthy"})
    except:
        return jsonify({"status": "error"})

# 首页
@app.route("/")
def index():
    return send_from_directory("templates", "index.html")

if __name__ == "__main__":
    print("===== 德语OCR识别系统（含TTS语音）完整运行 =====\n✅ 已开启国内镜像+SSL容错，修复模型下载报错")
    print("✅ 图片/语音访问地址：http://localhost:5000/uploads/文件名")
    app.run(host="0.0.0.0", port=5000, debug=True)
