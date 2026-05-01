# 德语图片 OCR + Ollama + qwen_tts 语音学习系统
## 一、项目简介
本项目是本地私有化部署的德语学习工具，完全基于 Ollama 本地大模型实现，无需第三方在线接口，断网可用、隐私安全。
### 核心流程：
上传德语图片 → Ollama 本地 AI 识别德语文字 → 智能语法纠错 + 中文翻译 → Qwen3-TTS 多音色语音生成 → 存入 SQLite 词库 → 网页端随时复习、播放跟读
## 二、项目各文件核心功能说明
### 1. app.py 后端核心服务
#### Ollama 本地 AI 能力  
调用本地 Ollama 大模型（默认 qwen3.5:latest）  
实现图片内德语句子 OCR 提取、语法拼写纠错、自动翻译成中文    
所有 AI 运算本地运行，不上传任何图片和文本到外网    
#### 图片处理服务
支持多图批量上传、自动压缩  
原图自动保存至 uploads/ 目录  
#### SQLite 词库数据库
自动存储：德语句子、中文释义、图片文件名、语音文件名、创建时间  
自动去重，重复句子不重复入库  
持久化记录语音生成状态，页面刷新不丢失语音按钮状态  
#### Qwen3-TTS 语音生成
内置 9 种可选音色：aiden、dylan、eric、ono_anna、ryan、serena、sohee、uncle_fu、vivian  
默认音色：uncle_fu  
生成语音自动存入 uploads/，数据库关联记录  
支持重新生成语音，自动删除旧语音文件  
#### 完整语音播放功能
正常倍速播放  
0.75 倍慢速跟读播放  
重新生成替换语音  
#### 网络兼容适配
内置 HuggingFace 国内镜像、SSL 证书容错  
解决国内下载 TTS 模型超时、SSL 协议报错问题  
#### Web 路由与接口
提供首页、句子词库页面  
提供图片 / 语音静态资源访问  
提供图片重识别、语音生成、句子更新等后端接口  
### 2. templates/index.html 首页（图片上传识别页）
支持点击选择、拖拽批量上传图片  
前端调用后端接口，由 Ollama 完成识别翻译  
实时展示德语原文 + 中文释义  
识别结果自动入库，支持跳转词库页面  
自适应移动端 / 桌面端  
### 3. templates/sentence_list.html 句子词库学习页
列表展示所有已入库的德语词汇句子  
每条记录展示：ID、德语句子、中文释义、创建时间、原图  
自动判断当前句子是否已生成语音，动态渲染按钮：  
无语音：显示「选择音色 + 生成语音」  
已有语音：显示正常播放、慢速播放、重新生成  
内置音色下拉选择框，生成 / 重生成可切换音色  
左侧句子列表支持收缩展开，节省屏幕空间  
支持图片点击弹窗放大预览  
支持调用 Ollama 重新 AI 纠错更新句子翻译  
### 4. .gitignore
忽略虚拟环境、缓存、编辑器配置、系统文件、uploads/、*.db 数据库等，避免无用文件提交到 GitHub。
### 5. requirements.txt
项目所有 Python 依赖清单，新用户可一键安装全部依赖。
## 三、新用户安装部署向导（Mac / Windows 通用）
### 环境前置要求
安装 Git  
安装 Python 3.10+  
安装 Ollama  
#### 步骤 1：安装并启动 Ollama
官网下载安装：https://ollama.com/  
终端拉取大模型（项目默认依赖）  
``` bash 
ollama pull qwen3.5:latest
```
确认本地服务正常：默认地址 http://localhost:11434
#### 步骤 2：克隆项目到本地
``` bash 
git clone git@github.com:betterleo/Deutsch_learn.git
cd Deutsch_learn
```
#### 步骤 3：创建并激活 Python 虚拟环境
创建虚拟环境
``` bash 
python -m venv venv
```

Mac / Linux 激活：
``` bash 
source venv/bin/activate
```

Windows 激活：
``` bash 
venv\Scripts\activate
```

#### 步骤 4：安装项目依赖
``` bash 
pip install -r requirements.txt
```

#### 步骤 5：启动项目
``` bash 
python app.py
```
 
#### 步骤 6：浏览器访问使用
``` plaintext
http://localhost:5000
```

## 四、基础使用流程
打开首页，上传德语习题 / 书本图片  
自动经由 Ollama 识别、纠错、翻译  
识别结果自动存入数据库词库  
进入「句子词库」页面  
选择音色 → 生成语音 → 正常 / 慢速播放跟读  
可随时重新 AI 纠错、重新生成语音  

## 五、项目目录说明
``` plaintext
Deutsch_learn/
├── app.py                # 后端主程序
├── requirements.txt      # 依赖列表
├── .gitignore            # Git忽略配置
├── german_sentence.db    #  SQLite词库数据库（自动生成）
├── uploads/              # 上传图片+生成语音存储目录（自动生成）
├── venv/                 # Python虚拟环境
└── templates/
    ├── index.html        # 首页上传识别页
    └── sentence_list.html # 词库+语音学习页
```
## 六、特性亮点
✅ 完全本地 Ollama 私有化，不上传数据  
✅ 支持 9 种 TTS 音色自由切换  
✅ 页面刷新记忆语音状态，不重复生成  
✅ 自适应手机 / 电脑端  
✅ 图片压缩、自动去重、旧语音自动清理  
✅ 国内网络适配，TTS 模型下载无 SSL / 超时报错  
