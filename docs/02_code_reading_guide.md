# DBSE-monitor 代码阅读指南

> 为初学者设计的循序渐进阅读路径  
> 每个文件都标注了"阅读目标"和"对应到你的项目中的功能"

---

## 推荐阅读顺序

```
第1天：理解模型结构
├── 1.1 Drowsiness/model.py              ← 从这里开始！（最简单）
└── 1.2 Emotion detection/model.py        ← 完全相同，略过

第2天：理解最简单的完整管线
├── 2.1 Drowsiness/notebook.py            ← 最完整的管线示例
├── 2.2 Drowsiness/grad_cam.py            ← BackPropagation推理工具
└── 2.3 返回重读 Drowsiness/notebook.py    ← 带着问题再读一遍

第3天：理解目标检测
├── 3.1 YoloV3/utils/utils.py             ← NMS和IoU基础工具
├── 3.2 YoloV3/utils/datasets.py          ← 数据加载和预处理
├── 3.3 YoloV3/models.py                  ← Darknet完整实现（最复杂）
├── 3.4 YoloV3/notebook.py                ← 盲区检测完整管线
└── 3.5 YoloV3/config/yolov3.cfg          ← YOLO配置（可选）

第4天：理解情绪检测
├── 4.1 Emotion detection/notebook.py     ← 多线程+音乐播放管线
└── 4.2 Emotion detection/visualize/grad_cam.py  ← 与Drowsiness版相同

第5天：理解Jetson硬件集成
├── 5.1 Jetson/Drowsiness/notebook.py     ← I2C+Twilio+GPS
├── 5.2 Jetson/YoloV3/notebook.py         ← MQTT+ESP32
└── 5.3 Arduino/DisplayMQTT/DisplayMQTT.ino  ← ESP32端程序
```

---

## 每个文件的阅读指南

### 1.1 Drowsiness/model.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解轻量级CNN如何用深度可分离卷积减少参数 |
| **对应你的项目** | 疲劳检测的眨眼分类模型 |

**阅读时应该问自己的问题：**

1. SeparableConv2d 和普通 Conv2d 有什么区别？为什么适合边缘设备？
2. ResidualBlock 的跳跃连接是做什么的？如果没有跳跃连接会怎样？
3. 输入 24×24 灰度图，经过4个残差块后，特征图尺寸变为多少？
4. 最终 AdaptiveAvgPool2d((1,1)) 替代了全连接层，有什么好处？
5. 模型总共有多少层？参数量大概多少？

### 2.1 Drowsiness/notebook.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解从摄像头到报警的完整管线 |
| **对应你的项目** | 疲劳检测主程序架构 |

**阅读时应该问自己的问题：**

1. 程序的总体流程是什么？（画出流程图）
2. 为什么需要两个线程？main() 和 disp() 各自的职责是什么？
3. Haar Cascade 检测敏感度参数 `sensi=20` 是什么意思？
4. 为什么代码中使用 BackPropagation 而不是普通的 model.forward()？
5. 时间阈值 1.5 秒和 3 秒分别对应什么状态？
6. 全局变量 eyess、cface 在多线程中共享是否安全？
7. 模型每帧重新加载意味着什么？实际演示时帧率会怎样？

### 2.2 Drowsiness/grad_cam.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解模型推理的包装器和可视化工具 |
| **对应你的项目** | 调试模型行为时的可视化参考 |

**阅读时应该问自己的问题：**

1. BackPropagation 和直接调用 model.forward() 有什么区别？
2. GradCAM 是怎么"看到"模型关注图像哪个区域的？
3. why does BackPropagation enable requires_grad on the input?

### 3.1 YoloV3/utils/utils.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解目标检测后处理的核心算法 |
| **对应你的项目** | 盲区目标检测的NMS和距离计算 |

**阅读时应该问自己的问题：**

1. non_max_suppression 的输入是什么？每一步在做什么？
2. IoU 是怎么计算的？为什么要用 clamp(min=0)？
3. conf_thres=0.5 和 nms_thres=0.4 分别过滤什么？
4. rescale_boxes 为什么需要，padding 是怎么处理的？

### 3.2 YoloV3/utils/datasets.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解图像预处理过程 |
| **对应你的项目** | 图像预处理管线 |

**阅读时应该问自己的问题：**

1. pad_to_square 为什么需要？不填充会怎样？
2. ImageFolder 的输出形状是什么？（通道数、宽高）
3. ListDataset 中的 normalize_labels 参数是什么意思？

### 3.3 YoloV3/models.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解YOLOv3的完整PyTorch实现（最复杂的文件） |
| **对应你的项目** | 目标检测模型的核心参考 |

**阅读时应该问自己的问题：**

1. parse_model_config 怎么解析 .cfg 文件？输出的列表是什么结构？
2. create_modules 支持几种层类型？各有什么作用？
3. YOLOLayer 的 anchor boxes 是怎么使用的？
4. 三个 YOLO Layer 分别检测什么尺度的物体？（大/中/小）
5. compute_grid_offsets 是什么作用？
6. load_darknet_weights 中的 cutoff 变量是做什么的？

### 3.4 YoloV3/notebook.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解从摄像头到盲区检测的完整管线 |
| **对应你的项目** | 盲区检测主程序架构 |

**阅读时应该问自己的问题：**

1. 摄像头帧是怎么被送入 DataLoader 的？
2. 距离估计公式中每个数字的含义是什么？
3. 什么情况下检测到的物体被认为"危险"（距离<3m）？
4. 为什么所有检测都用 W=640 来除？如果摄像头是 1280×720 怎么办？
5. check 值为什么 person 是 300cm？这个值合理吗？

### 4.1 Emotion detection/notebook.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解多线程情绪检测和音乐播放的协作方式 |
| **对应你的项目** | 驾驶员状态感知管线 |

**阅读时应该问自己的问题：**

1. detect_emotion() 和 music() 两个线程之间怎么通信？
2. 为什么用 pickle 文件做线程间通信？有什么风险？
3. 情绪映射规则是什么？
4. count 变量的逻辑对吗？（提示：<【潜在问题】>）
5. 每 10 秒切换一次音乐还是每 10 帧？

### 5.1 Jetson/Drowsiness/notebook.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解I2C硬件、Twilio SMS、GPS在系统中的集成方式 |
| **对应你的项目** | 碰撞检测+SMS紧急通知 |

**阅读时应该问自己的问题：**

1. MMA7455 加速计通讯协议是什么？读取了哪些寄存器？
2. 碰撞检测的阈值 sens=30 是什么单位？什么含义？
3. Twilio 发送 SMS 需要哪些参数？
4. 怎么获取 GPS 位置？为什么用 ip-api.com 而不是硬件GPS？
5. 这个文件需要替换哪些硬编码值才能实际工作？

### 5.2 Jetson/YoloV3/notebook.py

| 项目 | 说明 |
|------|------|
| **阅读目标** | 理解MQTT协议在车载外设中的应用 |
| **对应你的项目** | 盲区检测结果传输到车载显示器 |

**阅读时应该问自己的问题：**

1. MQTT broker 地址是 localhost:1883，为什么？
2. labelmod 编码格式是什么意思？（如 "m0", "c1"）
3. ESP32 端怎么解析这个编码？
4. publish 和 subscribe 的 QoS 是什么意思？

---

## 对应到你的驾驶安全项目

| 你的功能需求 | 参考模块 | 可复用程度 | 需要修改的方面 |
|-------------|---------|-----------|--------------|
| 车内驾驶员摄像头 | Drowsiness | 管线可复用 | 更换更现代的Face Detector（MTCNN/MediaPipe） |
| 车外盲区摄像头 | YoloV3 | 思路可复用 | 升级到YOLOv8，改进距离估计（双目/雷达） |
| 疲劳预警 | Drowsiness | 核心逻辑可复用 | 增加PERCLOS（闭眼比例）指标 |
| 扬声器报警 | Drowsiness | 可直接复用 | VLC替代为更轻量的方案（pygame） |
| 振动报警 | Jetson/YoloV3 | 思路参考 | 通过MQTT控制振动电机 |
| 心率检测 | 无 | 完全缺失 | 需要从零设计 |
| 云端平台可视化 | 无 | 完全缺失 | 需要设计数据上报和Dashboard |

---

## 阅读技巧

1. **先看流程图再看代码**：对每个模块，先在 docs/01_architecture_and_dataflow.md 中看对应的 Mermaid 图
2. **自上而下**：先看 notebook.py 的主循环理解整体流程，再深入 model.py 理解网络结构
3. **带着问题读**：对每个函数问"输入是什么？输出是什么？有什么副作用？"
4. **注意全局变量**：本项目大量使用全局变量作为线程间通信，这是最容易出错的地方
5. **关注标签**：代码中的【项目主线】【模型推理】【潜在问题】等标签帮助快速定位关键区域
