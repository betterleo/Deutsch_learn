import os
from dotenv import load_dotenv

load_dotenv()

# 配置参数
OLLAMA_HOST = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'qwen3.5:latest')  # 多模态模型
UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
MAX_CONTENT_LENGTH = os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024)
TIMEOUT = int(os.getenv('TIMEOUT', 120))

# 确保上传目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
