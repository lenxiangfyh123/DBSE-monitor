# DBSE-monitor 架构与数据流文档

> 基于 00_repository_audit.md 和学习型注释生成  
> 本文档描述系统的整体架构、数据流和模块间调用关系

---

## 总体架构

```mermaid
graph TB
    subgraph "输入层"
        CAM1[车内摄像头<br/>VideoCapture 0]
        CAM2[车外摄像头<br/>VideoCapture 0]
        ACCEL[MMA7455 加速度计<br/>仅 Jetson]
    end

    subgraph "感知层"
        subgraph "模块A: Drowsiness"
            HAAR1[Haar Cascade<br/>人脸+眼睛检测]
            CNN1[CNN 24×24<br/>眨眼分类]
        end
        subgraph "模块B: Emotion"
            HAAR2[Haar Cascade<br/>人脸检测]
            CNN2[CNN 48×48<br/>情绪分类]
        end
        subgraph "模块C: YoloV3"
            DG[Darknet-53<br/>骨干网络]
            YL[YOLO Layer ×3<br/>多尺度检测]
            NMS[NMS 后处理]
        end
    end

    subgraph "决策层"
        TT[时间阈值判断<br/>1.5s闭眼 / 3s视线离开]
        EM[情绪累计窗口<br/>10s连续判断]
        DE[距离估计<br/>相似三角形法]
        CD[碰撞检测<br/>加速度阈值]
    end

    subgraph "输出层"
        VLC1[VLC 播放 alarm.mp3]
        VLC2[VLC 播放音乐]
        GUI[OpenCV 窗口显示]
        MQTT[MQTT → ESP32<br/>仅 Jetson]
        SMS[Twilio SMS<br/>仅 Jetson]
    end

    subgraph "外部硬件 仅Jetson"
        ESP[ESP32 + OLED 128×32]
    end

    CAM1 --> HAAR1
    CAM1 --> HAAR2
    CAM2 --> DG
    HAAR1 --> CNN1
    HAAR2 --> CNN2
    DG --> YL
    YL --> NMS
    CNN1 --> TT
    CNN2 --> EM
    NMS --> DE
    ACCEL --> CD
    TT --> VLC1
    TT --> GUI
    EM --> VLC2
    EM --> GUI
    DE --> GUI
    DE --> MQTT
    MQTT --> ESP
    CD --> SMS
```

---

## 模块间集成状态

**三个模块是独立运行的，没有真正的集成**：

- `Drowsiness/notebook.py`、`YoloV3/notebook.py`、`Emotion detection/notebook.py` 各自独立启动
- 它们不共享模型、不共享摄像头、不共享内存
- 每个模块都有自己的 `while 1` 循环和自己的线程
- Jetson 版本也是如此，三个 notebook.py 需要分别运行
- 唯一的跨模块通信：Emotion detection 中 detection 线程和 music 线程通过 pickle 文件通信（极不安全）

---

## 模块A：疲劳检测数据流

```mermaid
sequenceDiagram
    participant CAM as 摄像头
    participant MAIN as main()线程
    participant PRE as preprocess()
    participant DROW as drow()
    participant NET as CNN模型
    participant VLC as VLC播放器
    participant DISP as disp()线程

    loop 每帧循环
        CAM->>MAIN: cap.read() BGR帧
        MAIN->>MAIN: cv2.imwrite(temp-images/img.jpg)
        MAIN->>DROW: 调用 drow()
        DROW->>NET: 加载模型（每帧！）
        DROW->>PRE: preprocess(img_path)
        PRE->>PRE: Haar 人脸检测
        PRE->>PRE: Haar 眼睛检测
        PRE-->>DROW: eyess[] 列表
        DROW->>NET: eye_status() BackPropagation
        NET-->>DROW: 'Close' or 'Open'
        DROW->>DROW: 时间阈值判断
        alt 闭眼>1.5s
            DROW->>VLC: p.play()
        else 视线离开>3s
            DROW->>VLC: p.play()
        else 正常
            DROW->>VLC: p.stop()
        end
        DROW->>DISP: 写入 display.jpg
    end
    loop 显示循环
        DISP->>DISP: imread(display.jpg)
        DISP->>DISP: imshow()
    end
```

### 关键函数调用链

```
main()
  ├── cap.read()                        # 读取摄像头帧
  ├── cv2.imwrite()                     # 写临时文件
  └── func() → drow()
        ├── preprocess()                # 人脸+眼睛检测
        │     ├── face_cascade.detectMultiScale()
        │     ├── eye_cascade.detectMultiScale()
        │     └── torchvision.transforms.ToTensor()
        ├── model.Model() + torch.load() # 【潜在问题】每帧加载
        └── eye_status()                # BackPropagation推理
              └── BackPropagation.forward()
```

---

## 模块B：盲区检测数据流

```mermaid
sequenceDiagram
    participant CAM as 摄像头
    participant MAIN as 主循环
    participant DL as DataLoader+ImageFolder
    participant DARK as Darknet模型
    participant NMS as non_max_suppression
    participant GUI as OpenCV窗口

    loop 每帧循环
        CAM->>MAIN: cap.read() BGR帧
        MAIN->>MAIN: BGR→RGB, imwrite(temp-img/frame.jpg)
        MAIN->>DL: DataLoader读取temp-img文件夹
        DL->>DL: pad_to_square → resize(416,416) → ToTensor
        DL-->>MAIN: input_img Tensor(1,3,416,416)
        MAIN->>DARK: model(input_img)
        DARK-->>MAIN: detections Tensor(1,N,85)
        MAIN->>NMS: non_max_suppression(detections, 0.5, 0.4)
        NMS-->>MAIN: 过滤后检测框列表
        loop 每个检测框
            MAIN->>MAIN: 左右位置判断(center vs W/3, 2W/3)
            MAIN->>MAIN: 距离估计 = (check×16)/(19×(x2/W))
            MAIN->>MAIN: 距离<3m → DNG警告
        end
        MAIN->>GUI: imwrite+imshow
    end
```

### 距离估计公式详解

```
distance = (check × 16) / (19 × (x2 / W))
```

| 参数 | 含义 | 值/来源 |
|------|------|---------|
| check | 目标近似物理宽度(cm) | person=300, car=220, motorcycle=120, bus=130, dog=50 |
| 16 | 标定距离(cm) | 19cm宽物体在16cm处填满画面 |
| 19 | 标定物体宽度(cm) | 相机标定预设值 |
| x2 | 检测框右边界像素 | 模型输出 |
| W | 图像宽度 | 硬编码640（与imshow尺寸一致） |

---

## 模块C：情绪检测数据流

```mermaid
sequenceDiagram
    participant CAM as 摄像头
    participant DET as detect_emotion()线程
    participant NET as CNN模型
    participant FILE as label文件(pickle)
    participant MUS as music()线程
    participant VLC as VLC播放器

    loop 检测循环
        CAM->>DET: cap.read()
        DET->>DET: Haar人脸检测
        DET->>DET: 人脸裁剪+48×48灰度化
        DET->>NET: BackPropagation.forward()
        NET-->>DET: 7类情绪概率
        DET->>FILE: pickle.dump(情绪标签)
        DET->>DET: imshow(标注图像)
    end

    loop 音乐循环(10s窗口)
        MUS->>FILE: pickle.load(情绪标签)
        alt 情绪=Angry
            MUS->>VLC: 播放 music/Chill/*.mp3
        else 情绪=Sad
            MUS->>VLC: 播放 music/Happy/*.mp3
        else 情绪=Happy/Neutral
            MUS->>VLC: 播放 music/Favs/*.mp3
        end
    end
```

---

## Jetson 版特有数据流

### 加速度计 → SMS 通知

```mermaid
sequenceDiagram
    participant ACCEL as MMA7455(I2C)
    participant THREAD as readAccel()线程
    participant MAIN as main()线程
    participant TWILIO as Twilio API
    participant IPAPI as ip-api.com
    participant SMS as 手机

    loop 持续轮询
        ACCEL->>THREAD: I2C读取x,y,z三轴
        THREAD->>THREAD: 与mem值比较
        alt abs(差值) > sens(30)
            THREAD->>THREAD: 碰撞检测为真
            THREAD->>MAIN: 标记碰撞
        end
    end
    MAIN->>IPAPI: requests.get('http://ip-api.com/json')
    IPAPI-->>MAIN: 经纬度+地址
    MAIN->>TWILIO: client.messages.create()
    TWILIO->>SMS: "Alert! Accident detected. Location: GoogleMaps链接"
```

### YOLO → MQTT → ESP32

```mermaid
sequenceDiagram
    participant YOLO as YoloV3主循环
    participant MQTT as paho-mqtt
    participant BROKER as Mosquitto Broker
    participant ESP32 as ESP32+OLED

    loop 每帧
        YOLO->>YOLO: 检测框+距离+位置
        YOLO->>YOLO: 编码为labelmod字符串
        Note over YOLO: 格式: [类别码][位置码]
        YOLO->>MQTT: mqttc.publish('inTopic', labelmod)
        MQTT->>BROKER: 发布消息
        BROKER->>ESP32: 订阅推送
        ESP32->>ESP32: labelmod[0]→LED/蜂鸣器
        ESP32->>ESP32: labelmod[1]→振动电机
    end
```

---

## 数据格式汇总

| 阶段 | 数据形状 | 数据类型 | 说明 |
|------|---------|---------|------|
| 摄像头帧 | (H, W, 3) | uint8 BGR | cv2.VideoCapture(0) |
| 眨眼模型输入 | (1, 1, 24, 24) | FloatTensor | 灰度、归一化 |
| 情绪模型输入 | (1, 1, 48, 48) | FloatTensor | 灰度人脸 |
| YOLO模型输入 | (1, 3, 416, 416) | FloatTensor | RGB、正方形填充 |
| YOLO模型输出 | (1, N, 85) | FloatTensor | cx,cy,w,h,obj_conf,80×cls |
| NMS输出 | (M, 7) | FloatTensor | x1,y1,x2,y2,conf,cls_conf,cls |
| MQTT消息 | str | 字符串 | "m0", "c1", "p0"等 |
