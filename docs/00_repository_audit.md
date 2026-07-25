# DBSE-monitor 仓库审计报告

> **审计日期**: 2026-07-26  
> **审计范围**: 只读分析，未修改任何代码  
> **审计工具**: VSCode + 静态代码审查  

---

# 1. 项目总体目标

本项目是一个**驾驶安全监控系统**，旨在解决两大驾驶安全问题：

1. **驾驶员疲劳/分心检测**：通过车内摄像头实时监测驾驶员的眼睛状态，当检测到闭眼超过一定时间或视线离开道路时，发出声音警报。
2. **盲区目标检测**：通过车外摄像头使用 YOLOv3 检测盲区内的行人、车辆、摩托车等目标，估计距离并在危险距离内发出警告。
3. **驾驶员情绪检测**：分析驾驶员面部情绪（愤怒、悲伤、中性等），根据情绪自动播放相应的音乐以改善驾驶员心理状态。
4. **碰撞检测与紧急通知**（仅 Jetson）：通过加速度计检测碰撞，利用 Twilio 发送 SMS 紧急通知并附带 GPS 定位。
5. **外设显示**（仅 Jetson）：通过 ESP32 + OLED 屏幕 + MQTT 协议在车内显示盲区目标类型和位置。

系统分为**普通电脑版（Laptop Test）**和**Jetson Nano 版**两套代码。

---

# 2. 目录结构

```
DBSE-monitor-master/
│
├── Drowsiness/                          # 【疲劳/分心检测模块】
│   │                                    #   可在普通电脑运行：是
│   │                                    #   是否必须在 Jetson 运行：否
│   │                                    #   依赖额外硬件：摄像头、扬声器
│   │
│   ├── Model/                           # 预训练模型权重
│   │   ├── BlinkModel.t7                #   主模型（眨眼检测）
│   │   ├── model_10_64.t7               #   备选模型
│   │   └── model_4_64.t7                #   备选模型
│   ├── haar_models/                     # Haar Cascade 模型文件
│   │   ├── haarcascade_eye.xml          #   眼睛检测
│   │   └── haarcascade_frontalface_default.xml  # 人脸检测
│   ├── temp-images/                     # 临时图像输出目录
│   ├── train/                           # 训练代码和数据集
│   │   ├── dataset/                     #   眼部图像数据集 (.zip)
│   │   ├── model.py                     #   模型定义（与根 model.py 重复）
│   │   ├── train.py                     #   训练脚本
│   │   └── README.md
│   ├── Notebook.ipynb                   # Jupyter Notebook 入口
│   ├── notebook.py                      # ★ 主入口（Python 脚本版）
│   ├── model.py                         # ★ CNN 模型定义
│   ├── grad_cam.py                      # Grad-CAM 可视化工具
│   ├── alarm.mp3                        # 报警音频文件
│   ├── img.jpg                          # 测试图片
│   └── README.md
│
├── YoloV3/                              # 【盲区目标检测模块】
│   │                                    #   可在普通电脑运行：是
│   │                                    #   是否必须在 Jetson 运行：否
│   │                                    #   依赖额外硬件：摄像头、扬声器
│   │
│   ├── config/                          # YOLO 模型配置
│   │   ├── yolov3.cfg                   #   YOLOv3 完整版配置
│   │   ├── yolov3-tiny.cfg              #   YOLOv3-tiny 轻量版配置
│   │   ├── coco.data                    #   COCO 数据集配置
│   │   ├── custom.data                  #   自定义数据集配置
│   │   └── create_custom_model.sh       #   自定义模型生成脚本
│   ├── data/                            # 数据和类别标签
│   │   ├── coco.names                   #   COCO 80 类别名称
│   │   ├── samples/                     #   测试样本图片
│   │   └── custom/                      #   自定义训练数据
│   ├── weights/                         # YOLO 权重（需手动下载）
│   │   └── download_weights.sh          #   权重下载脚本
│   ├── utils/                           # 工具模块
│   │   ├── datasets.py                  #   数据加载器
│   │   ├── utils.py                     #   NMS、IoU、mAP 等工具函数
│   │   ├── parse_config.py              #   配置文件解析器
│   │   ├── augmentations.py             #   数据增强
│   │   └── logger.py                    #   TensorFlow 日志（未在 notebook 中使用）
│   ├── temp-img/                        # 临时图像目录
│   ├── temp-img-disp/                   # 显示图像目录
│   ├── Notebook.ipynb                   # Jupyter Notebook 入口
│   ├── notebook.py                      # ★ 主入口（Python 脚本版）
│   ├── models.py                        # ★ YOLOv3 Darknet 模型定义
│   └── README.md
│
├── Emotion detection/                   # 【情绪检测模块】
│   │                                    #   可在普通电脑运行：是
│   │                                    #   是否必须在 Jetson 运行：否
│   │                                    #   依赖额外硬件：摄像头、扬声器
│   │
│   ├── model/                           # 预训练模型
│   │   └── emotions.t7                  #   情绪识别模型权重
│   ├── music/                           # 音乐播放列表
│   │   ├── Chill/                       #   安抚音乐
│   │   ├── Happy/                       #   快乐音乐
│   │   └── Favs/                        #   收藏音乐
│   ├── temp-images/                     # 临时图像目录
│   ├── temp-music/                      # 临时音乐目录
│   ├── train/                           # 训练代码
│   │   ├── model.py                     #   模型定义（与根 model.py 重复）
│   │   ├── train.py                     #   训练脚本
│   │   └── dataset/                     #   数据集说明
│   ├── visualize/                       # 可视化工具
│   │   ├── grad_cam.py                  #   Grad-CAM 可视化
│   │   └── haarcascade_frontalface_default.xml  # 人脸检测
│   ├── Notebook.ipynb                   # Jupyter Notebook 入口
│   ├── notebook.py                      # ★ 主入口（Python 脚本版）
│   ├── model.py                         # ★ CNN 模型定义
│   ├── README.md
│   └── label                            # 通信文件（pickle 序列化）
│
├── Jetson/                              # 【Jetson Nano 版本】（与上述三个目录高度重复）
│   │                                    #   是否必须在 Jetson 运行：是（部分模块）
│   │
│   ├── Drowsiness/                      #   疲劳检测（Jetson 版）
│   │   └── notebook.py                  #   增加 I2C 加速度计、Twilio SMS、GPS 定位
│   ├── Emotion detection/               #   情绪检测（Jetson 版）
│   │   └── notebook.py                  #   与普通版几乎相同
│   ├── YoloV3/                          #   盲区检测（Jetson 版）
│   │   └── notebook.py                  #   增加 MQTT 输出到 ESP32
│   └── README.md                        #   Jetson 硬件和软件设置说明
│
├── Arduino/                             # 【ESP32 外设程序】
│   └── DisplayMQTT/
│       └── DisplayMQTT.ino              #   ESP32 OLED 显示程序
│
├── requirements.txt                     # Python 依赖（Windows/Anaconda 导出）
├── README.md                            # 项目总览
├── LICENSE
├── .gitignore
└── .gitattributes
```

---

# 3. 四条主要程序链路

## 3.1 疲劳与分心检测链路

```
摄像头输入 → 人脸检测(Haar Cascade) → 眼睛检测(Haar Cascade) → 图像预处理
→ PyTorch CNN模型 → 睁眼/闭眼判断 → 时间阈值(1.5s/3s) → 声音报警(VLC)
```

| 项目 | 说明 |
|------|------|
| **输入** | 摄像头实时帧（VideoCapture(0)），彩色 BGR 图像 |
| **关键文件** | `Drowsiness/notebook.py`（主入口）, `Drowsiness/model.py`（CNN定义）, `Drowsiness/grad_cam.py`（BackPropagation） |
| **关键函数** | `main()` 主循环, `func()` 调度, `drow()` 核心逻辑, `preprocess()` 图像预处理, `eye_status()` 模型推理, `disp()` 显示线程 |
| **模型输入尺寸** | (1, 24, 24) 灰度图 |
| **模型输出** | 2 类：Close / Open |
| **最终输出** | OpenCV 窗口显示 + VLC 播放 alarm.mp3 |
| **外部依赖** | PyTorch, torchvision, OpenCV, VLC (python-vlc), PIL |
| **运行入口** | `python notebook.py`（在 Drowsiness 目录下执行） |

**链路详细步骤**：

1. `cap = cv2.VideoCapture(0)` 打开摄像头
2. 主线程 `main()` 循环：读取帧 → 写入 `temp-images/img.jpg`
3. 调用 `func()` → `drow()`：
   - `preprocess()`: Haar Cascade 检测人脸 → 在人脸 ROI 中检测眼睛 → 裁剪并 resize 到 24×24 → 转灰度 → 转 Tensor
   - 每帧重新加载模型 `model = model.Model(num_classes=2)` 和权重 → **性能问题**
   - `eye_status()`: BackPropagation 前向推理，返回 "Close" 或 "Open"
4. 时间判断：
   - 检测到眼睛且为 "Close"：累积闭眼时间，超过 1.5s 标记 "Distracted" 并报警
   - 未检测到眼睛（视线离开）：超过 3s 标记 "Drowsy" 并报警
   - 眼睛睁开：停止报警
5. 显示线程 `disp()` 循环显示 `temp-images/display.jpg`

---

## 3.2 盲区目标检测链路

```
摄像头输入 → 图像写入临时目录 → DataLoader(ImageFolder) → YOLOv3(Darknet-53)
→ NMS非极大值抑制 → 类别和检测框 → 左右位置判断 → 距离估计(相似三角形)
→ 危险筛选(<3m) → OpenCV显示 / MQTT输出(Jetson版)
```

| 项目 | 说明 |
|------|------|
| **输入** | 摄像头实时帧（VideoCapture(0)），彩色 BGR 图像 |
| **关键文件** | `YoloV3/notebook.py`（主入口）, `YoloV3/models.py`（Darknet 模型）, `YoloV3/utils/utils.py`（NMS等）, `YoloV3/utils/datasets.py`（ImageFolder） |
| **关键函数** | 主循环体, `Darknet.forward()`, `non_max_suppression()`, `rescale_boxes()`, `load_classes()` |
| **模型输入尺寸** | (1, 3, 416, 416) RGB 图像 |
| **模型输出** | (N, 85) Tensor — N个检测框，每框含 x, y, w, h, obj_conf, 80个class_scores |
| **最终输出** | OpenCV 窗口显示检测结果 + 距离标签；Jetson 版通过 MQTT 发送标签到 ESP32 |
| **外部依赖** | PyTorch, torchvision, OpenCV, PIL, matplotlib；Jetson 版额外需要 paho-mqtt |
| **运行入口** | `python notebook.py`（在 YoloV3 目录下执行） |

**距离估计算法**：

使用相似三角形原理：`distance = (check * 16) / (19 * (x2.item() / W))`

其中 `check` 为各类别的近似物理宽度（cm），`16` 和 `19` 为相机标定参数（19cm 宽物体在 16cm 处刚好填满画面）。类别宽度预设值：
- person: 300cm（注释中注明原值 70cm，可能为了降低灵敏度）
- car: 220cm
- motorcycle: 120cm
- dog: 50cm

---

## 3.3 情绪检测链路

```
摄像头输入 → 人脸检测(Haar Cascade) → 人脸裁剪 → 图像预处理(灰度+resize 48×48)
→ 情绪分类模型(CNN) → 情绪累计判断(10s窗口) → 音乐选择(VLC播放)
```

| 项目 | 说明 |
|------|------|
| **输入** | 摄像头实时帧（VideoCapture(0)），彩色 BGR 图像 |
| **关键文件** | `Emotion detection/notebook.py`（主入口）, `Emotion detection/model.py`（CNN定义）, `Emotion detection/visualize/grad_cam.py`（BackPropagation） |
| **关键函数** | `detection()` 线程, `music()` 线程, `detect_emotion()`, `preprocess()`, `plotImage()` |
| **模型输入尺寸** | (1, 1, 48, 48) 灰度图 |
| **模型输出** | 7 类：Angry, Disgust, Fear, Happy, Sad, Surprised, Neutral |
| **最终输出** | OpenCV 窗口显示情绪标签 + VLC 播放对应音乐 |
| **外部依赖** | PyTorch, torchvision, OpenCV, VLC (python-vlc), PIL, pickle |
| **运行入口** | `python notebook.py`（在 Emotion detection 目录下执行） |

**情绪到音乐映射**：
- Angry → music/Chill/（安抚音乐）
- Sad → music/Happy/（快乐音乐）
- Happy/Neutral → music/Favs/（收藏音乐）
- 每 10 秒（连续 10 帧同情绪）触发一次音乐切换
- 情绪未变化时不切换播放列表

---

## 3.4 Jetson 硬件功能链路

```
┌──────────────────────────────────────────────────────┐
│                   Jetson Nano                         │
│                                                      │
│  ┌─────────────┐   ┌──────────┐   ┌──────────────┐  │
│  │ USB 摄像头   │   │ I2C 总线  │   │ HDMI/蓝牙音频 │  │
│  │ (盲区+车内)  │   │          │   │              │  │
│  └──────┬──────┘   └────┬─────┘   └──────┬───────┘  │
│         │               │                │           │
│  ┌──────▼──────────────▼────────────────▼───────┐    │
│  │        Drowsiness/Jetson notebook.py          │    │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────────┐  │    │
│  │  │ 疲劳检测  │ │ 加速度计  │ │ VLC 声音报警  │  │    │
│  │  └──────────┘ │ MMA7455  │ └──────────────┘  │    │
│  │               └────┬─────┘                   │    │
│  │                    ▼                         │    │
│  │            ┌──────────────┐                  │    │
│  │            │ 碰撞检测     │                  │    │
│  │            │ (阈值判断)   │                  │    │
│  │            └──────┬───────┘                  │    │
│  │                   ▼                          │    │
│  │            ┌──────────────┐                  │    │
│  │            │ Twilio SMS   │                  │    │
│  │            │ + GPS 定位   │                  │    │
│  │            └──────────────┘                  │    │
│  └──────────────────────────────────────────────┘    │
│                                                      │
│  ┌──────────────────────────────────────────────┐    │
│  │        YoloV3/Jetson notebook.py              │    │
│  │  ┌──────────┐      ┌─────────────────────┐   │    │
│  │  │ YOLOv3   │─────▶│ MQTT Publish        │   │    │
│  │  │ 盲区检测  │      │ topic: "inTopic"    │   │    │
│  │  └──────────┘      └─────────┬───────────┘   │    │
│  └──────────────────────────────┼────────────────┘    │
│                                 │                     │
│                    ┌────────────▼────────────┐        │
│                    │     Mosquitto MQTT      │        │
│                    │     Broker (本地)       │        │
│                    └────────────┬────────────┘        │
│                                 │ WiFi                │
│                    ┌────────────▼────────────┐        │
│                    │        ESP32            │        │
│                    │  ┌──────────────────┐   │        │
│                    │  │ OLED 128×32 显示  │   │        │
│                    │  │ LED 左/右指示灯   │   │        │
│                    │  └──────────────────┘   │        │
│                    └─────────────────────────┘        │
│                                                      │
│  网络服务:                                            │
│  ┌──────────────┐  ┌──────────────┐                  │
│  │  Twilio API  │  │ ip-api.com   │                  │
│  │  (SMS通知)   │  │  (GPS定位)   │                  │
│  └──────────────┘  └──────────────┘                  │
└──────────────────────────────────────────────────────┘
```

**关键区别**：

| 功能 | 普通版 | Jetson 版 |
|------|--------|-----------|
| 疲劳检测 | ✓ | ✓ |
| YOLOv3 盲区检测 | ✓ | ✓ |
| 情绪检测 | ✓ | ✓ |
| 加速度计碰撞检测 | ✗ | ✓ (I2C MMA7455) |
| Twilio SMS 通知 | ✗ | ✓ |
| GPS 定位 | ✗ | ✓ (ip-api.com) |
| MQTT 输出到 ESP32 | ✗ | ✓ (paho-mqtt) |
| ESP32 OLED 显示 | ✗ | ✓ (Arduino) |

---

# 4. 关键代码阅读清单

| 序号 | 文件路径 | 文件作用 | 重要程度 | 推荐阅读顺序 | 重点关注 |
|------|----------|----------|----------|-------------|----------|
| 1 | `Drowsiness/notebook.py` | 疲劳检测主入口，双线程架构 | 必须读 | 1 | 主循环逻辑、线程协作、时间阈值判断、模型加载方式 |
| 2 | `Drowsiness/model.py` | 眨眼检测 CNN 模型定义 | 必须读 | 2 | 模型架构（SeparableConv2d + ResidualBlock）、输入输出维度 |
| 3 | `Drowsiness/grad_cam.py` | Grad-CAM/BackPropagation 推理包装器 | 建议读 | 3 | `BackPropagation` 类的 forward 方法、概率排序返回 |
| 4 | `YoloV3/models.py` | YOLOv3 Darknet 完整实现 | 必须读 | 4 | `Darknet` 类、`YOLOLayer`、`load_darknet_weights`、`create_modules` |
| 5 | `YoloV3/notebook.py` | YOLOv3 目标检测主入口 | 必须读 | 5 | 距离估计算法、左右位置判断、NMS 阈值、检测过滤逻辑 |
| 6 | `YoloV3/utils/utils.py` | NMS、IoU、mAP、坐标转换 | 必须读 | 6 | `non_max_suppression`、`rescale_boxes`、`build_targets` |
| 7 | `YoloV3/utils/datasets.py` | ImageFolder 和 ListDataset 数据加载器 | 建议读 | 7 | `ImageFolder.__getitem__`、pad_to_square 逻辑 |
| 8 | `YoloV3/utils/parse_config.py` | YOLO .cfg 解析器 | 建议读 | 8 | `parse_model_config` 键值解析逻辑 |
| 9 | `Emotion detection/notebook.py` | 情绪检测主入口，双线程架构 | 必须读 | 9 | detection/music 线程协作、情绪累计窗口、通信文件机制 |
| 10 | `Emotion detection/model.py` | 情绪检测 CNN 模型定义 | 必须读 | 10 | 与 Drowsiness/model.py 完全相同（可复用） |
| 11 | `Emotion detection/visualize/grad_cam.py` | Grad-CAM 可视化工具 | 建议读 | 11 | 与 Drowsiness/grad_cam.py 完全相同 |
| 12 | `Jetson/Drowsiness/notebook.py` | Jetson 版疲劳检测 | 建议读 | 12 | 增加的 I2C 加速度计、Twilio SMS、GPS 定位代码 |
| 13 | `Jetson/YoloV3/notebook.py` | Jetson 版 YOLOv3 | 建议读 | 13 | 增加的 MQTT 输出代码、on_connect/on_message 回调 |
| 14 | `Jetson/Emotion detection/notebook.py` | Jetson 版情绪检测 | 暂时跳过 | — | 与普通版几乎完全相同 |
| 15 | `Arduino/DisplayMQTT/DisplayMQTT.ino` | ESP32 OLED 显示程序 | 暂时跳过 | — | MQTT 订阅格式、硬件引脚定义、WiFi 凭证模板 |
| 16 | `Drowsiness/train/train.py` | 眨眼检测训练脚本 | 建议读 | A1 | 数据加载方式、训练参数 |
| 17 | `Emotion detection/train/train.py` | 情绪检测训练脚本 | 建议读 | A2 | 数据加载方式、训练参数、学习率衰减策略 |
| 18 | `YoloV3/utils/logger.py` | TensorFlow 日志工具 | 暂时跳过 | — | notebook.py 中未实际使用 |
| 19 | `YoloV3/utils/augmentations.py` | 数据增强（水平翻转） | 暂时跳过 | — | 仅训练时使用 |
| 20 | `YoloV3/config/*.cfg` | YOLO 模型配置文件 | 建议读 | S1 | anchor 配置、网络层级结构 |

---

# 5. 普通电脑版本和 Jetson 版本的区别

## 5.1 代码重复情况

三个核心功能模块在根目录和 `Jetson/` 目录下各有一份，**高度重复**：

| 模块 | 重复内容 | 差异点 |
|------|---------|--------|
| Drowsiness | model.py, grad_cam.py **完全相同** | Jetson 版 notebook.py 增加约 50 行 I2C/Twilio/GPS 代码 |
| Emotion detection | model.py, visualize/grad_cam.py **完全相同** | notebook.py 仅 `current_dir` 获取方式不同，其余几乎相同 |
| YoloV3 | models.py, utils/, config/, data/ **完全相同** | Jetson 版 notebook.py 增加约 40 行 MQTT 代码 |

## 5.2 Jetson 版增加的功能

1. **I2C 加速度计**：`smbus` 库驱动 MMA7455，读取 X/Y/Z 三轴加速度，检测突变判断碰撞
2. **Twilio SMS 通知**：通过 `twilio.rest.Client` 发送 SMS，附带 GPS 坐标链接
3. **GPS 定位**：通过 `ip-api.com` 免费 API 获取公网 IP 对应的地理位置
4. **MQTT 通信**：通过 `paho-mqtt` 向 Mosquitto Broker 发布盲区目标信息
5. **ESP32/Arduino 外设**：独立的 Arduino 程序，通过 WiFi 连接 MQTT Broker，接收消息并驱动 OLED + LED

## 5.3 硬件/系统依赖

| 依赖 | 涉及模块 | 硬件/系统要求 |
|------|---------|-------------|
| I2C (`smbus`) | Jetson/Drowsiness | Jetson I2C 总线 1，MMA7455 加速度计 (地址 0x1D) |
| MQTT (`paho-mqtt`) | Jetson/YoloV3, Arduino | Mosquitto Broker 服务运行中，ESP32 通过 WiFi 连接 |
| Twilio (`twilio`) | Jetson/Drowsiness | Twilio 账户、SID、Token、验证过的手机号、互联网连接 |
| GPS (`ip-api.com`) | Jetson/Drowsiness | 互联网连接 |
| ESP32 + OLED | Arduino | ESP32 开发板、SSD1306 OLED、WiFi 网络 |

## 5.4 在 Windows 电脑测试时的建议

- **优先使用根目录** `Drowsiness/`、`YoloV3/`、`Emotion detection/` 下的文件
- **不要直接运行** `Jetson/` 目录下的 notebook.py，因为：
  - `Jetson/Drowsiness/notebook.py` 会尝试 `import smbus`（Windows 不支持）
  - `Jetson/YoloV3/notebook.py` 会尝试连接 `localhost:1883` MQTT Broker
  - 即使能安装对应包，运行也会因缺少硬件而报错或行为异常
- `Jetson/Emotion detection/notebook.py` 相对安全，但没必要（与普通版功能相同）

---

# 6. 环境与依赖审计

## 6.1 代码中真实 import 的依赖

### 核心 Python 依赖（代码明确要求）

| 包名 | import 位置 | 用途 |
|------|------------|------|
| `torch` | 所有 notebook.py, model.py | PyTorch 深度学习框架 |
| `torchvision` | Drowsiness, Emotion detection | transforms, ImageFolder 等 |
| `opencv-python` (cv2) | 所有 notebook.py | 摄像头读取、图像处理、Haar Cascade |
| `PIL` (Pillow) | 所有 notebook.py, YOLO datasets.py | 图像读取和格式转换 |
| `numpy` | YOLO models.py, utils | 数值计算 |
| `matplotlib` | 多处 | 但实际用于显示而非核心功能 |
| `python-vlc` | Drowsiness, Emotion detection | 音频播放 |
| `pickle` (标准库) | Emotion detection | 线程间通信 |
| `threading` (标准库) | Drowsiness, Emotion detection | 多线程 |
| `tqdm` | YOLO utils/utils.py (ap_per_class) | 进度条 |

### 可选/Jetson 专用依赖

| 包名 | import 位置 | 用途 | 环境 |
|------|------------|------|------|
| `paho-mqtt` | Jetson/YoloV3/notebook.py | MQTT 通信 | Jetson |
| `smbus` | Jetson/Drowsiness/notebook.py | I2C 加速度计 | Jetson (Linux) |
| `twilio` | Jetson/Drowsiness/notebook.py | SMS 通知 | Jetson |
| `requests` | Jetson/Drowsiness/notebook.py | GPS API 调用 | Jetson |
| `urllib.request` | Jetson/Drowsiness/notebook.py | GPS API 调用 | Jetson |
| `json` (标准库) | Jetson/Drowsiness/notebook.py | GPS 数据解析 | Jetson |

### 训练专用依赖

| 包名 | import 位置 | 用途 |
|------|------------|------|
| `torchsummary` | Emotion detection/train/train.py | 模型结构摘要（仅 CPU 时） |
| `csv` (标准库) | Emotion detection/train/train.py | CSV 数据集读取 |
| `glob` (标准库) | Drowsiness/train/train.py | 文件列表 |
| `tensorflow` | YoloV3/utils/logger.py | TensorBoard 日志（仅训练时用） |

## 6.2 外部系统软件依赖

| 软件 | 用途 | 必须 | 备注 |
|------|------|------|------|
| VLC media player | 音频播放后端 | 是 | `python-vlc` 需要系统已安装 VLC |
| Mosquitto MQTT Broker | MQTT 消息中转 | Jetson 版必须 | 需在 Jetson 上安装运行 |
| Jupyter Notebook | 交互式开发环境 | 推荐但不必须 | 可直接运行 .py 文件 |
| Arduino IDE | ESP32 程序烧录 | Jetson 版必须 | 编译烧录 DisplayMQTT.ino |

## 6.3 requirements.txt 审计

### 严重问题

1. **本地路径引用** — 以下包来自 `file:///C:/ci/...` 路径，绝对无法在其他机器安装：
   - `argon2-cffi @ file:///C:/ci/argon2-cffi_1596828585465/work`
   - `importlib-metadata @ file:///C:/ci/importlib-metadata_1593446511143/work`
   - `ipykernel @ file:///C:/ci/ipykernel_1596190155316/work/dist/ipykernel-5.3.4-py3-none-any.whl`
   - `ipython @ file:///C:/ci/ipython_1593447482397/work`
   - `jupyter-client @ file:///tmp/build/80754af9/jupyter_client_1594826976318/work`
   - `notebook @ file:///C:/ci/notebook_1596840175976/work`
   - `numpy @ file:///C:/ci/numpy_and_numpy_base_1596215850360/work`
   - `parso @ file:///tmp/build/80754af9/parso_1596826841367/work`
   - `Pillow @ file:///C:/ci/pillow_1594298230227/work`
   - `pycparser @ file:///tmp/build/80754af9/pycparser_1594388511720/work`
   - `wcwidth @ file:///tmp/build/80754af9/wcwidth_1593447189090/work`

2. **系统特定包**：
   - `pywin32==301` — 仅 Windows
   - `pywinpty==0.5.7` — 仅 Windows
   - `wincertstore==0.2` — 仅 Windows

3. **代码中实际使用但未列出的包**：
   - `python-vlc` ✅ 已列出
   - `paho-mqtt` ❌ **未列出**
   - `smbus` ❌ **未列出**（仅 Linux/Jetson）
   - `twilio` ❌ **未列出**
   - `requests` ❌ **未列出**
   - `tensorflow` ❌ **未列出**（仅 logger.py 使用，非核心）

4. **列出了但实际未使用的包**：
   - `pylint`, `autopep8`, `isort`, `astroid`, `mccabe`, `wrapt` — IDE 辅助工具，非项目依赖
   - `cycler` — matplotlib 的依赖，不应直接列出
   - `Send2Trash`, `bleach`, `defusedxml`, `mistune`, `pandocfilters` — Jupyter 内部依赖
   - `mkl-fft`, `mkl-random`, `mkl-service` — Anaconda 内部依赖

5. **版本问题**：
   - `torch==1.6.0` + `torchvision==0.7.0` 对应 CUDA 10.2，对于当前 PyTorch 版本来说已过时【根据旧依赖推测】
   - `Jinja2==2.11.3` 存在已知安全漏洞【根据旧依赖推测】
   - 该 requirements.txt 是 `pip freeze` 的全量导出，包含了大量非直接依赖

### 建议的 Python 版本范围

- Python 3.7 ~ 3.9 【根据旧依赖推测】— PyTorch 1.6.0 在上线时正式支持的最高 Python 版本
- 如果更新 PyTorch 到 1.12+ 可使用 Python 3.10 【需要实际测试确认】

### 建议的最小安装命令

```bash
# 核心依赖（普通电脑版）
pip install torch torchvision opencv-python Pillow matplotlib tqdm python-vlc

# Jetson 附加
pip install paho-mqtt twilio requests

# Jetson 系统级（apt）
sudo apt-get install python3-opencv python3-smbus
```

---

# 7. 模型和资源文件检查

## 7.1 疲劳检测模块需要

| 文件 | 代码预期路径 | 仓库中存在 | 备注 |
|------|-------------|-----------|------|
| BlinkModel.t7 | `Drowsiness/Model/BlinkModel.t7` | ✅ 已存在 | 主模型，~4MB |
| haarcascade_frontalface_default.xml | `Drowsiness/haar_models/` | ✅ 已存在 | OpenCV 预训练 |
| haarcascade_eye.xml | `Drowsiness/haar_models/` | ✅ 已存在 | OpenCV 预训练 |
| alarm.mp3 | `Drowsiness/alarm.mp3` | ✅ 已存在 | 报警音频 |
| temp-images/ 目录 | `Drowsiness/temp-images/` | ✅ 已存在 | 运行时写入 |

## 7.2 YOLOv3 目标检测需要

| 文件 | 代码预期路径 | 仓库中存在 | 备注 |
|------|-------------|-----------|------|
| **yolov3.weights** | `YoloV3/weights/yolov3.weights` | ❌ **不存在** | **必须下载** (~237MB)，gitignored |
| yolov3.cfg | `YoloV3/config/yolov3.cfg` | ✅ 已存在 | 模型结构配置 |
| coco.names | `YoloV3/data/coco.names` | ✅ 已存在 | 80 类别标签 |
| temp-img/ 目录 | `YoloV3/temp-img/` | ✅ 已存在 | 运行时写入 |
| temp-img-disp/ 目录 | `YoloV3/temp-img-disp/` | ✅ 已存在 | 运行时写入 |

> **关键操作**：运行前需执行 `cd YoloV3/weights && bash download_weights.sh` 或手动下载 https://pjreddie.com/media/files/yolov3.weights

## 7.3 情绪检测需要

| 文件 | 代码预期路径 | 仓库中存在 | 备注 |
|------|-------------|-----------|------|
| emotions.t7 | `Emotion detection/model/emotions.t7` | ✅ 已存在 | 情绪分类模型 |
| haarcascade_frontalface_default.xml | `Emotion detection/visualize/` | ✅ 已存在 | OpenCV 预训练 |
| music/Chill/ | `Emotion detection/music/Chill/` | ✅ 已存在 | 2 首 mp3 |
| music/Happy/ | `Emotion detection/music/Happy/` | ✅ 已存在 | 2 首 mp3 |
| music/Favs/ | `Emotion detection/music/Favs/` | ✅ 已存在 | 2 首 mp3 |
| temp-images/ 目录 | `Emotion detection/temp-images/` | ✅ 已存在 | |
| temp-music/ 目录 | `Emotion detection/temp-music/` | ✅ 已存在 | |

---

# 8. 推荐跑通顺序

## 第 1 步：疲劳检测电脑 CPU 版 ⭐ 最容易

| 项目 | 说明 |
|------|------|
| **成功标准** | OpenCV 窗口显示摄像头画面，检测到人脸和眼睛，闭眼时播放报警音 |
| **前置条件** | 1. Python 3.7+ 和核心依赖已安装<br>2. VLC 已安装<br>3. 电脑有摄像头<br>4. 工作目录设为 `Drowsiness/` |
| **启动命令** | `python notebook.py`（在 `Drowsiness/` 目录下） |
| **可能的错误** | 1. 无摄像头 → `cv2.VideoCapture(0)` 返回空帧<br>2. VLC 未安装 → DLL 错误<br>3. cv2.imshow 窗口名包含路径 → 显示异常（见第 9 节） |
| **下一步** | 验证成功后尝试 YOLOv3 |

## 第 2 步：YOLOv3 单张图片版

| 项目 | 说明 |
|------|------|
| **成功标准** | 对 `data/samples/` 中的图片运行检测，输出带检测框的结果 |
| **前置条件** | 1. 已下载 `yolov3.weights` 到 `YoloV3/weights/`<br>2. 工作目录设为 `YoloV3/` |
| **启动命令** | 需要修改代码，将读取摄像头的部分改为读取 `data/samples/` 中的图片（当前代码直接读摄像头） |
| **可能的错误** | 1. 权重缺失 → FileNotFoundError<br>2. 模型加载耗时长（~237MB 权重） |
| **下一步** | 接入摄像头 |

## 第 3 步：YOLOv3 摄像头版

| 项目 | 说明 |
|------|------|
| **成功标准** | 实时显示摄像头画面和检测框，输出距离和位置标签 |
| **前置条件** | 同上 + 摄像头可用 |
| **启动命令** | `python notebook.py`（在 `YoloV3/` 目录下） |
| **可能的错误** | 1. CPU 推理可能非常慢（每帧 > 1 秒），画面卡顿<br>2. 权重在每帧循环前加载一次（正确的），但模型未使用 GPU 时可能 OOM |
| **下一步** | 情绪识别 |

## 第 4 步：情绪识别版

| 项目 | 说明 |
|------|------|
| **成功标准** | 检测人脸情绪并显示标签，根据情绪播放对应音乐 |
| **前置条件** | 1. 核心依赖 + VLC 已安装<br>2. 工作目录设为 `Emotion detection/`<br>3. 音乐目录有 mp3 文件<br>4. `temp-music/` 目录存在 |
| **启动命令** | `python notebook.py`（在 `Emotion detection/` 目录下） |
| **可能的错误** | 1. 模型每帧重复加载（性能问题）<br>2. `temp-music/play.mp3` 和 `play.mp4` 的用途不明确<br>3. 多线程中 pickle 文件可能冲突 |
| **下一步** | MQTT |

## 第 5 步：MQTT（仅 Jetson 或 Linux）

| 项目 | 说明 |
|------|------|
| **成功标准** | MQTT 消息正确发送到 Broker，ESP32 接收并显示 |
| **前置条件** | 1. Mosquitto Broker 已安装运行<br>2. ESP32 已烧录程序并连接同网络<br>3. 运行环境在 Jetson 上 |
| **启动命令** | `python notebook.py`（在 `Jetson/YoloV3/` 目录下） |
| **可能的错误** | 1. MQTT 连接失败 → on_connect 回调在定义前被引用<br>2. 网络不通 |

## 第 6 步：Jetson 和硬件功能

| 项目 | 说明 |
|------|------|
| **成功标准** | 完整系统运行：疲劳检测 + 盲区检测 + 碰撞检测 SMS + OLED 显示 |
| **前置条件** | Jetson Nano + 所有硬件连接正确 + 网络配置正确 |
| **启动命令** | 分别运行各模块的 notebook.py（或合并运行） |
| **可能的错误** | 1. I2C 设备地址不匹配<br>2. Twilio 凭据为空<br>3. 网络不稳定导致 API 调用失败 |

---

# 9. 已发现问题

| # | 文件 & 位置 | 问题描述 | 预期报错 | 严重程度 | 最小修复方向 |
|---|-----------|---------|---------|---------|-------------|
| 1 | `Drowsiness/notebook.py` L100-102 | **模型每帧重复加载** — `drow()` 函数内每帧都执行 `model.Model()` 和 `torch.load()` | 性能极差，CPU 上可能 2-5 秒/帧 | 🔴 高 | 将模型加载移到循环外 |
| 2 | `Drowsiness/notebook.py` L161-162 | **OpenCV 窗口名包含路径分隔符** — `cv2.imshow(current_dir+'/temp-images/image', img)` 把文件路径当窗口名 | imshow 窗口名异常，可能显示不了 | 🟡 中 | 使用固定字符串窗口名如 `"Drowsiness Monitor"` |
| 3 | `Drowsiness/notebook.py` L20 | **VLC Player 在主线程启动前已创建** — 可能导致在某些平台上初始化失败 | 不定时的 VLC 错误 | 🟡 中 | 将 `p = vlc.MediaPlayer(...)` 移入 `main()` 或延迟初始化 |
| 4 | `Emotion detection/notebook.py` L108-113 | **模型每帧重复加载** — `detect_emotion()` 内每帧创建新模型实例 | 性能极差 | 🔴 高 | 将模型加载移到循环外 |
| 5 | `Emotion detection/notebook.py` L94 | **cv2.imshow 窗口名使用路径** — 同问题 #2 | 窗口名异常 | 🟡 中 | 使用固定字符串窗口名 |
| 6 | `Emotion detection/notebook.py` L95 | **cv2.waitKey 返回值赋值但未使用** — `k = cv2.waitKey(30) & 0xff` 但 k 未用于退出判断 | 程序只能强制终止 | 🟡 中 | 添加 `if k == 27: break` 退出逻辑 |
| 7 | `Emotion detection/train/train.py` L31 | **变量 `file_path` 未定义** — 直接在 `with open(file_path, 'r')` 中使用未定义的变量 | `NameError: name 'file_path' is not defined` | 🔴 高 | 添加 `file_path = current_dir + '/dataset/emotions.csv'` 或类似定义 |
| 8 | `Jetson/YoloV3/notebook.py` L19-22 | **回调函数在定义前被引用** — `mqttc.on_connect = on_connect` 在 `def on_connect()` 之前执行 | `NameError: name 'on_connect' is not defined` | 🔴 高 | 将回调赋值移到函数定义之后 |
| 9 | `Jetson/Drowsiness/notebook.py` L91-93 | **硬编码 Twilio 凭据** — `account_sid = "XXXX..."` 和 `auth_token = "XXXX..."` 使用占位符 | 运行时 API 调用失败（如用户未替换） | 🔴 高 | 使用环境变量或配置文件 |
| 10 | `Jetson/Drowsiness/notebook.py` L95 | **硬编码电话号码** — `phone = "+XXXXXXXXXXXX"` 和 `from_="++XXXXXXXXXXXX"` | 发送到错误号码或失败 | 🔴 高 | 使用环境变量或配置文件 |
| 11 | `Jetson/Drowsiness/notebook.py` L98 | **`requests` 未 import** — 第 98 行使用 `requests.get()` 但 import 语句中缺少 `import requests` | `NameError: name 'requests' is not defined` | 🔴 高 | 添加 `import requests` |
| 12 | `Jetson/Drowsiness/notebook.py` L106 | **`stop()` 函数未定义** — `send()` 函数调用 `stop()` 但未定义 | `NameError: name 'stop' is not defined` | 🔴 高 | 实现 stop() 或移除该调用 |
| 13 | `Jetson/Drowsiness/notebook.py` L61 | **`sens` 变量作用域问题** — 全局设置 `sens=30`，但 `readAccel()` 中使用的 `sens` 需要是全局变量 | 如果 `readAccel` 中未声明 global 可能使用局部变量 | 🟡 中 | 添加 `global sens` 声明 |
| 14 | `YoloV3/notebook.py` L31 | **无退出条件** — `while 1:` 无限循环，无 `cv2.waitKey` 退出检查 | 只能 Ctrl+C 或强制终止 | 🟡 中 | 添加 ESC 键退出逻辑 |
| 15 | `YoloV3/notebook.py` L75-77 | **越界检测低通滤波有问题** — `break` 只跳出 for 循环而非跳过该检测框 | 一个越界框导致整帧跳过 | 🟡 中 | 将 `break` 改为 `continue` |
| 16 | `YoloV3/notebook.py` L112 | **距离计算公式精度问题** — `distance=(check*16)/(19*(x2.item()/W))` 对于竖屏摄像头可能不准确 | 距离估计偏差大 | 🟢 低 | 使用更准确的相机标定 |
| 17 | `YoloV3/utils/logger.py` L1 | **import tensorflow 但项目主要用 PyTorch** — 混合框架增加依赖复杂度 | 安装 tensorflow 时可能冲突 | 🟢 低 | 改为 PyTorch 版 TensorBoard 或移除该文件 |
| 18 | 所有 notebook.py | **Windows 路径反斜杠** — `current_dir + '/path'` 在 Windows 可能产生混合路径 | 路径拼接正确性依赖 `os.path.join` 或 Windows 容错 | 🟡 中 | 使用 `os.path.join(current_dir, 'path')` |
| 19 | `Drowsiness/notebook.py` | **eyess 列表全局共享未加锁** — `preprocess` 写入而 `drow` 读取，多线程并发可能冲突 | 偶发性 IndexError 或数据不一致 | 🟡 中 | 添加 `threading.Lock` 保护 |
| 20 | `Emotion detection/notebook.py` | **pickle 文件未加锁** — detection 线程写入 label 文件，music 线程同时读取 | 偶发性 pickle 反序列化错误 | 🟡 中 | 使用 `threading.Lock` 或 `queue.Queue` |
| 21 | `Drowsiness/notebook.py` L153 | **摄像头读取失败未检查** — `ret, img = cap.read()` 未检查 ret 值 | 摄像头断开后持续读取空帧 | 🟡 中 | 添加 `if not ret: break` 或重试逻辑 |
| 22 | `Emotion detection/notebook.py` L137 | **摄像头读取失败未检查** — 同上 | 同上 | 🟡 中 | 同上 |
| 23 | 全部 notebook.py | **多线程无法优雅停止** — 所有 while 1 循环无退出标志 | Ctrl+C 可能留下僵尸线程 | 🟡 中 | 添加全局 `running` 标志和 `try/finally` 清理 |
| 24 | `YoloV3/notebook.py` L75-77 | **`x1>5000` 等判断使用硬编码阈值** — 5000 像素对于不同分辨率可能不适用 | 在 4K 摄像头上可能过滤不掉异常检测 | 🟢 低 | 使用基于图像尺寸的比例阈值 |
| 25 | `Jetson/YoloV3/notebook.py` L17 | **全局变量 `objects` 定义两次** — 第 17 行和 29 行有冲突的定义 | 以最后定义为准，但造成混淆 | 🟢 低 | 删除冗余定义 |

---

# 10. VSCode 跑通路线

> **注意**：以下为建议方案，目前不执行。

## 10.1 创建虚拟环境

```powershell
# 在项目根目录
python -m venv venv

# 激活虚拟环境 (PowerShell)
.\venv\Scripts\Activate.ps1
```

## 10.2 安装依赖

```powershell
# 最小核心依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python Pillow matplotlib tqdm python-vlc
```

## 10.3 VSCode 选择解释器

- `Ctrl+Shift+P` → `Python: Select Interpreter` → 选择 `.\venv\Scripts\python.exe`

## 10.4 检查前置条件

```powershell
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import vlc; print('VLC:', vlc.libvlc_get_version().decode())"
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera:', cap.isOpened()); cap.release()"
```

## 10.5 下载 YOLO 权重

```powershell
# 手动下载并放置
# URL: https://pjreddie.com/media/files/yolov3.weights
# 目标路径: YoloV3/weights/yolov3.weights
```

## 10.6 正确的工作目录

**关键**：每个 `notebook.py` 使用 `current_dir = dirname(__file__)` 来定位资源文件，因此**必须在对应目录下运行**：

| 模块 | 工作目录 | 命令 |
|------|---------|------|
| 疲劳检测 | `Drowsiness/` | `python notebook.py` |
| YOLOv3 | `YoloV3/` | `python notebook.py` |
| 情绪检测 | `Emotion detection/` | `python notebook.py` |

不要在项目根目录运行这些脚本。

## 10.7 启动命令

```powershell
# 示例：从项目根目录进入
cd Drowsiness
python notebook.py
```

## 10.8 判断程序是否成功

| 指标 | 成功的标志 |
|------|-----------|
| 疲劳检测 | 弹出 OpenCV 窗口显示摄像头画面，检测到人脸画框，闭眼时听到报警声 |
| YOLOv3 | 弹出 OpenCV 窗口显示检测结果，物体上画框和类别标签 |
| 情绪检测 | 弹出 OpenCV 窗口显示人脸和情绪标签，听到音乐播放 |

## 10.9 停止程序

由于所有程序都是无限循环且无退出键：
- **Ctrl+C** 在终端中断
- 如果线程残留，关闭终端窗口

---

# 11. 项目架构图

## 11.1 软件模块图

```mermaid
graph TB
    subgraph "DBSE-monitor 系统"
        direction TB
        
        subgraph "视觉感知层"
            A[Haar Cascade<br>人脸/眼睛检测]
            B[CNN 眨眼分类模型<br>24×24 灰度图 → Open/Close]
            C[CNN 情绪分类模型<br>48×48 灰度图 → 7类情绪]
            D[YOLOv3 Darknet-53<br>416×416 RGB → 80类目标检测]
        end
        
        subgraph "决策层"
            E[疲劳/分心判断<br>时间阈值逻辑]
            F[情绪累计判断<br>10秒窗口投票]
            G[盲区危险筛选<br>距离 < 3m + 位置判断]
        end
        
        subgraph "输出层"
            H[VLC 声音报警]
            I[VLC 音乐播放]
            J[OpenCV 画面显示]
            K[MQTT 消息发布<br>仅 Jetson]
        end
        
        subgraph "硬件层 仅 Jetson"
            L[I2C MMA7455<br>加速度计]
            M[ESP32 + OLED<br>盲区显示器]
            N[Twilio SMS<br>碰撞通知]
            O[ip-api.com<br>GPS 定位]
        end
    end
    
    A --> B
    A --> C
    B --> E
    C --> F
    D --> G
    E --> H
    E --> J
    F --> I
    F --> J
    G --> J
    G --> K
    K --> M
    L --> N
    N --> O
```

## 11.2 运行时数据流图

```mermaid
flowchart LR
    subgraph 输入
        CAM1[车内摄像头]
        CAM2[车外摄像头]
        ACCEL[MMA7455 加速度计<br>仅 Jetson]
    end
    
    subgraph 处理管线
        direction TB
        
        subgraph 管线1 [疲劳/分心检测]
            FD1[人脸检测] --> FD2[眼睛ROI提取]
            FD2 --> FD3[24×24 灰度转换]
            FD3 --> FD4[CNN 眨眼推理]
            FD4 --> FD5[时间累计判断]
        end
        
        subgraph 管线2 [情绪检测]
            ED1[人脸检测] --> ED2[48×48 灰度转换]
            ED2 --> ED3[CNN 情绪推理]
            ED3 --> ED4[10秒累计判断]
        end
        
        subgraph 管线3 [盲区检测]
            BD1[YOLOv3 推理] --> BD2[NMS 非极大值抑制]
            BD2 --> BD3[左右位置判断]
            BD3 --> BD4[距离估计]
        end
    end
    
    subgraph 输出
        OUT1[扬声器报警]
        OUT2[音乐播放]
        OUT3[画面显示]
        OUT4[MQTT → ESP32]
        OUT5[SMS 紧急通知]
    end
    
    CAM1 --> 管线1
    CAM1 --> 管线2
    CAM2 --> 管线3
    ACCEL --> OUT5
    
    管线1 --> OUT1
    管线1 --> OUT3
    管线2 --> OUT2
    管线2 --> OUT3
    管线3 --> OUT3
    管线3 --> OUT4
```

## 11.3 普通电脑与 Jetson 分层对比图

```mermaid
graph TB
    subgraph "普通电脑 (Windows/Mac/Linux)"
        direction TB
        N_CAM[USB 摄像头] --> N_CV[OpenCV 采集]
        N_CV --> N_MODEL[PyTorch 模型推理<br>CPU 或 GPU]
        N_MODEL --> N_OUT[OpenCV GUI + VLC 音频]
    end
    
    subgraph "Jetson Nano"
        direction TB
        J_CAM[USB 摄像头 ×2] --> J_CV[OpenCV 采集]
        J_CV --> J_MODEL[PyTorch 模型推理<br>Jetson GPU]
        J_MODEL --> J_OUT[多种输出]
        
        J_OUT --> J_GUI[OpenCV GUI]
        J_OUT --> J_VLC[VLC 音频]
        J_OUT --> J_MQTT[MQTT Broker]
        
        J_MQTT --> J_ESP32[ESP32 + OLED]
        
        J_ACCEL[I2C MMA7455] --> J_CRASH[碰撞检测]
        J_CRASH --> J_TWILIO[Twilio API]
        J_TWILIO --> J_SMS[SMS 通知 + GPS链接]
    end
    
    N_CAM -.->|"相同逻辑<br>不同硬件路径"| J_CAM
    N_MODEL -.->|"完全相同的模型<br>和推理代码"| J_MODEL
    
    style N_OUT fill:#e1f5e1
    style J_TWILIO fill:#ffe1e1
    style J_MQTT fill:#ffe1e1
    style J_ACCEL fill:#ffe1e1
    style J_ESP32 fill:#ffe1e1
```

---

# 12. 对我的项目的参考价值

## 12.1 可直接参考的功能

| 功能 | 参考价值 | 说明 |
|------|---------|------|
| **疲劳检测 Haar Cascade + CNN 管线** | ⭐⭐⭐⭐⭐ | 人脸检测 → 眼睛裁剪 → 24×24 灰度 CNN → 时序判断的完整架构可直接复用 |
| **CNN 模型架构 (SeparableConv2d + ResidualBlock)** | ⭐⭐⭐⭐⭐ | 轻量级模型设计，适合 Jetson 和嵌入式设备 |
| **眼状态时间阈值判断逻辑** | ⭐⭐⭐⭐ | 1.5秒/3秒的两级阈值设计思路值得借鉴 |
| **Grad-CAM 可视化工具 (grad_cam.py)** | ⭐⭐⭐⭐ | 可直接复用的可视化模块，调试模型行为 |
| **YOLOv3 目标检测 + 距离估计** | ⭐⭐⭐ | 相似三角形距离估计方法论，但建议升级到 YOLOv8 |
| **双线程架构** | ⭐⭐⭐ | detection + 输出分离的线程模型可参考 |
| **情绪检测 + 音乐映射** | ⭐⭐⭐ | 情绪到音乐的逻辑和 10 秒窗口设计可参考 |
| **ESP32 MQTT 外设显示** | ⭐⭐⭐ | Arduino 代码结构、MQTT 消息格式设计有参考价值 |

## 12.2 只能参考思路的功能

| 功能 | 参考价值 | 说明 |
|------|---------|------|
| **加速度计碰撞检测** | ⭐⭐ | 阈值判断逻辑可参考，但硬件不同需更换驱动 |
| **Twilio SMS 通知** | ⭐⭐ | 紧急通知流程设计可参考，实现方式可能需要更新 |
| **ip-api.com GPS 定位** | ⭐⭐ | 思路可参考，但建议改用更可靠的方案 |
| **整体系统集成架构** | ⭐⭐ | 模块划分方式可参考，但代码耦合度需改进 |

## 12.3 完全缺失的功能

| 功能 | 说明 |
|------|------|
| **心率检测** | 本项目完全没有心率检测功能，需要从零设计 |
| **云端平台可视化** | 本项目无任何云端组件，数据仅本地处理 |
| **振动报警** | 仅使用声音报警，无振动输出 |
| **数据持久化/日志** | 无任何数据记录功能 |
| **多摄像头融合** | 虽有两个摄像头但独立运行，无融合逻辑 |
| **夜间/低光照适配** | Haar Cascade 和 YOLO 在低光照下效果差，无红外适配 |

## 12.4 后续可能需要替换的旧技术

| 旧技术 | 替换建议 | 原因 |
|--------|---------|------|
| **PyTorch 1.6.0** | PyTorch 2.x | 安全性、性能、API 兼容性 |
| **YOLOv3** | YOLOv8 或 YOLO-NAS | 更好的精度和速度，原生 PyTorch 实现 |
| **Haar Cascade** | MTCNN 或 MediaPipe Face | 精度和鲁棒性远优于 Haar |
| **.t7 格式** | .pt 或 .pth 格式 | 新版 PyTorch 推荐格式 |
| **python-vlc** | pygame 或 simpleaudio | VLC 依赖过重，轻量场景不需要 |
| **pickle 线程通信** | queue.Queue | 更安全的线程间通信 |
| **ip-api.com** | 车载 GPS 模块 | 网络定位不可靠，离线不可用 |
| **Twilio REST API v1** | 检查是否需升级到新 API | Twilio 已停止部分旧 API |

## 12.5 最值得优先理解的代码

按学习价值从高到低排序：

1. **`Drowsiness/notebook.py`** — 疲劳检测的完整管线，包含人脸检测、CNN 推理、时间逻辑、声音报警、多线程
2. **`Drowsiness/model.py`** — 轻量级 CNN 架构，SeparableConv2d + ResidualBlock 设计
3. **`YoloV3/models.py`** — YOLOv3 的完整 PyTorch 实现，包含 Darknet、YOLOLayer、权重加载
4. **`YoloV3/utils/utils.py`** — NMS、IoU 等核心检测工具函数
5. **`Jetson/Drowsiness/notebook.py`** — 完整的硬件集成案例（I2C、SMS、GPS）

---

> **审计完成**。这是一份只读分析报告，后续如需修改代码、安装依赖或执行测试，请基于本报告中的发现制定计划。
