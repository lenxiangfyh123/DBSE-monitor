# DBSE-monitor 运行环境需求

> 分别列出每个模块的最低运行需求和 Windows/Jetson 差异

---

## 一、疲劳检测（Drowsiness）最低运行需求

### 软件依赖

| 软件 | 版本 | 安装方式 | 用途 |
|------|------|---------|------|
| Python | 3.7 ~ 3.9 | 官方安装包 | 运行环境 |
| PyTorch (CPU) | 1.6.0+ | `pip install torch==1.6.0+cpu` | CNN推理 |
| torchvision | 0.7.0+ | `pip install torchvision==0.7.0+cpu` | transforms图像预处理 |
| OpenCV (opencv-python) | 4.x | `pip install opencv-python` | 摄像头、Haar Cascade、图像处理 |
| Pillow | 7.x+ | `pip install Pillow` | 图像I/O |
| matplotlib | 3.x | `pip install matplotlib` | 图像读取（mpimg） |
| python-vlc | 3.x | `pip install python-vlc` | 音频播放（需系统安装VLC） |
| VLC Media Player | 3.x | 官网下载安装 | python-vlc的后端 |

### 模型和资源

| 资源 | 路径（相对Drowsiness目录） | 状态 |
|------|--------------------------|------|
| BlinkModel.t7 | Model/BlinkModel.t7 | ✅ 已存在 |
| haarcascade_frontalface_default.xml | haar_models/ | ✅ 已存在 |
| haarcascade_eye.xml | haar_models/ | ✅ 已存在 |
| alarm.mp3 | alarm.mp3 | ✅ 已存在 |
| temp-images/ 目录 | temp-images/ | ✅ 已存在 |

### 硬件需求

| 硬件 | 必须 | 说明 |
|------|------|------|
| USB摄像头 | 是 | VideoCapture(0)，支持任何Windows兼容摄像头 |
| 扬声器/耳机 | 是 | 播放报警音 |

### Windows vs Jetson

| 项目 | Windows | Jetson Nano |
|------|---------|-------------|
| 依赖包 | torch CPU版 | torch for Jetson (ARM64) |
| 摄像头 | 任何USB摄像头 | USB摄像头 |
| VLC | 需安装Windows版 | sudo apt install vlc |
| python-vlc | pip安装即可 | 可能需要libvlc-dev |
| SMBus | 不需要 | sudo apt install python3-smbus |
| Twilio | 不需要 | pip install twilio |
| requests | 不需要 | pip install requests |

---

## 二、YOLOv3 最低运行需求

### 软件依赖

| 软件 | 版本 | 安装方式 | 用途 |
|------|------|---------|------|
| Python | 3.7 ~ 3.9 | 官方安装包 | 运行环境 |
| PyTorch | 1.6.0+ | pip安装 | Darknet推理（CPU版很慢） |
| torchvision | 0.7.0+ | pip安装 | transforms, ImageFolder |
| OpenCV | 4.x | pip install opencv-python | 摄像头、图像绘制 |
| Pillow | 7.x+ | pip install Pillow | 图像I/O |
| matplotlib | 3.x | pip install matplotlib | 未直接使用 |
| numpy | 1.x | pip install numpy | 数值计算 |
| tqdm | 4.x | pip install tqdm | 训练时进度条 |

### 模型和资源

| 资源 | 路径（相对YoloV3目录） | 状态 | 下载方式 |
|------|----------------------|------|---------|
| yolov3.weights | weights/yolov3.weights | ❌ 缺失 | https://pjreddie.com/media/files/yolov3.weights |
| yolov3.cfg | config/yolov3.cfg | ✅ 已存在 | — |
| coco.names | data/coco.names | ✅ 已存在 | — |
| temp-img/ 目录 | temp-img/ | ✅ 已存在 | — |
| temp-img-disp/ 目录 | temp-img-disp/ | ✅ 已存在 | — |

### 硬件需求

| 硬件 | 必须 | 说明 |
|------|------|------|
| USB摄像头 | 是 | VideoCapture(0) |
| 独立GPU | 强烈建议 | CPU推理YOLOv3每帧>2秒，无法实时 |

### Windows vs Jetson

| 项目 | Windows | Jetson Nano |
|------|---------|-------------|
| GPU | CUDA GPU (NVIDIA) | Jetson GPU (共享内存) |
| 推理速度 | GPU: ~50ms/帧, CPU: >2s/帧 | ~200ms/帧 |
| MQTT | 不需要 | 需要paho-mqtt + Mosquitto Broker |
| ESP32 | 不需要 | 需ESP32开发板+OLED |

---

## 三、情绪识别最低运行需求

### 软件依赖

| 软件 | 版本 | 安装方式 | 用途 |
|------|------|---------|------|
| Python | 3.7 ~ 3.9 | 官方安装包 | 运行环境 |
| PyTorch (CPU) | 1.6.0+ | pip安装 | CNN推理 |
| torchvision | 0.7.0+ | pip安装 | transforms |
| OpenCV | 4.x | pip install opencv-python | 摄像头、人脸检测 |
| Pillow | 7.x+ | pip install Pillow | 图像I/O |
| matplotlib | 3.x | pip install matplotlib | mpimg图像读取 |
| python-vlc | 3.x | pip install python-vlc | 音乐播放 |
| VLC | 3.x | 官网下载 | 音频后端 |
| pickle | (标准库) | — | 线程间通信 |

### 模型和资源

| 资源 | 路径（相对Emotion detection目录） | 状态 |
|------|--------------------------------|------|
| emotions.t7 | model/emotions.t7 | ✅ 已存在 |
| haarcascade_frontalface_default.xml | visualize/ | ✅ 已存在 |
| music/Chill/*.mp3 | music/Chill/ | ✅ 已存在(2首) |
| music/Happy/*.mp3 | music/Happy/ | ✅ 已存在(2首) |
| music/Favs/*.mp3 | music/Favs/ | ✅ 已存在(2首) |
| temp-images/ 目录 | temp-images/ | ✅ 已存在 |
| temp-music/ 目录 | temp-music/ | ✅ 已存在 |
| temp-music/play.mp3 | temp-music/play.mp3 | ⚠️ 需初始化（pickle文件） |

### 硬件需求

| 硬件 | 必须 | 说明 |
|------|------|------|
| USB摄像头 | 是 | VideoCapture(0) |
| 扬声器/耳机 | 是 | 播放音乐 |

---

## 四、Jetson 完整运行需求

### 额外软件依赖（相对于普通电脑版）

| 软件 | 安装方式 | 用途 | 备注 |
|------|---------|------|------|
| paho-mqtt | `pip install paho-mqtt` | MQTT客户端 | Jetson/YoloV3 |
| smbus | `sudo apt install python3-smbus` | I2C通信 | Jetson/Drowsiness |
| twilio | `pip install twilio` | SMS发送 | Jetson/Drowsiness |
| requests | `pip install requests` | HTTP请求(GPS API) | Jetson/Drowsiness |
| Mosquitto Broker | `sudo apt install mosquitto mosquitto-clients` | MQTT服务 | Jetson/YoloV3 |

### 额外硬件需求

| 硬件 | 型号 | 连接方式 | 用途 |
|------|------|---------|------|
| MMA7455 加速度计 | MMA7455L | I2C总线1 (地址0x1D) | 碰撞检测 |
| ESP32 开发板 | ESP32 DevKit | WiFi | MQTT客户端 |
| OLED 显示屏 | SSD1306 128×32 | I2C (ESP32端) | 盲区信息显示 |
| LED ×2 | — | GPIO (ESP32端) | 左/右指示灯 |
| 蜂鸣器 | — | GPIO (ESP32端) | 报警 |
| 振动电机 ×2 | — | GPIO (ESP32端) | 左/右振动 |

### 网络需求

| 服务 | 用途 | 替代方案 |
|------|------|---------|
| Twilio API | SMS通知 | 如果不需要SMS可省略 |
| ip-api.com | GPS定位 | 可替换为硬件GPS模块 |
| WiFi网络 | ESP32 MQTT连接 | 必须 |

### 准备工作清单

1. [ ] Jetson Nano 安装 JetPack SDK
2. [ ] 安装 Mosquitto Broker 并启动服务
3. [ ] 烧录 DisplayMQTT.ino 到 ESP32
4. [ ] 连接 MMA7455 到 I2C 总线（SDA=Pin3, SCL=Pin5）
5. [ ] 配置 ESP32 WiFi 和 MQTT Broker IP
6. [ ] 注册 Twilio 账户并获取 SID/Token
7. [ ] 验证手机号在 Twilio
8. [ ] 替换代码中的硬编码凭据为真实值

---

## 五、Windows 最小化运行方案

如果只验证功能、不追求性能：

```powershell
# 1. 创建虚拟环境
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. 安装核心依赖（CPU版）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python Pillow matplotlib tqdm python-vlc

# 3. 安装系统软件
# - 下载安装 VLC Media Player: https://www.videolan.org/
# - 下载 yolov3.weights 放到 YoloV3/weights/

# 4. 验证
python -c "import cv2; print(cv2.__version__)"
python -c "import torch; print(torch.__version__)"
python -c "import vlc; print(vlc.libvlc_get_version().decode())"

# 5. 运行（在对应目录下）
cd Drowsiness
python notebook.py
```

### 可能遇到的问题

| 症状 | 原因 | 解决办法 |
|------|------|---------|
| `ImportError: No module named 'cv2'` | OpenCV未安装 | `pip install opencv-python` |
| `vlc.libvlc_get_version()` 报错 | VLC未安装或不在PATH | 安装VLC，重启终端 |
| 摄像头画面全黑 | 被其他程序占用 | 关闭其他摄像头应用 |
| 画面卡顿（>2秒/帧） | CPU运行YOLOv3 | 正常现象，需GPU加速 |
| `FileNotFoundError: yolov3.weights` | 权重未下载 | 下载到 YoloV3/weights/ |
| `NameError: name 'time' is not defined` | 缺少import | 暂时的代码bug，后续章节修复 |
