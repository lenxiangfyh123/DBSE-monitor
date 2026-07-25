# ============================================================================
# 【硬件相关】文件：notebook.py — YOLOv3 实时目标检测（Jetson 版本，带 MQTT 输出至 ESP32）
#
# 与笔记本版本 (YoloV3/notebook.py) 的核心区别：
#   1. 增加 paho-mqtt 客户端，将最近目标的类别+位置编码通过 MQTT 发送给 ESP32
#   2. 距离估计逻辑简化：仅跟踪 300 单位内最近的目标，发布其 labelmod 编码
#   3. labelmod 格式：单字符类别码(m/p/c/d) + 位置码(0=右, 1=左)，如 "m1" / "p0"
#   4. 不使用 time 模块做 FPS 计算
#   5. 摄像头帧写入 temp-img/test.jpg（笔记本版本写 frame.jpg）
#   6. objects 列表作为各类别距离估计系数：[person, car, motorcycle, dog]
#
# 【输入】摄像头实时视频流（cv2.VideoCapture(0)，Jetson 平台摄像头）
# 【输出】带检测框的实时画面窗口 + MQTT 消息至 ESP32（topic: inTopic）
# 【主要依赖】torch, cv2, paho-mqtt, PIL, utils (自定义), models (Darknet)
# 【运行平台】NVIDIA Jetson（嵌入式边缘设备）
# 【阅读顺序】文件头 → MQTT 初始化 → 模型加载 → 主循环 → MQTT 发布
# ============================================================================

from __future__ import division
from models import *
from utils.utils import *
from utils.datasets import *
import os
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torch.autograd import Variable
import cv2
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from os.path import dirname, join
# 【外部服务】导入 paho-mqtt 库，用于与 ESP32 建立 MQTT 通信
# paho 是 Python 的 MQTT 客户端库，负责连接 MQTT Broker 并收发消息
import paho.mqtt.client as paho

# 【硬件相关】各类别的距离估计基准系数 objects 列表
# 索引：0=person(人), 1=car(汽车), 2=motorcycle(摩托车), 3=dog(狗)
# 该系数用于距离公式：distance = (check × 16) / (19 × (x2 / W))
# 系数越大，同等框宽下估计距离越远（单位：米）
# 注：这里有两行 objects 定义，第二行会覆盖第一行，实际生效的是 person=300
objects=[240,220,120,50] #person:70, cars:220, motorcycle:120, dogs:50

# ============================================================================
# 【MQTT通信】paho-mqtt 客户端初始化
# 该 MQTT 客户端连接到本地 Broker（localhost:1883），用于将检测结果发送至 ESP32
# ============================================================================

# 【MQTT通信】创建 MQTT 客户端实例
mqttc = paho.Client()

# 【潜在问题】以下四行回调函数注册（on_connect, on_message, on_publish, on_subscribe）
# 发生在对应函数定义之前（函数定义在第 41 行之后）。在 Python 中脚本按顺序执行，
# 运行至此行时 on_connect 等标识符尚未定义，会抛出 NameError。
# 当前阶段暂不修改，以保持原项目行为
# 【MQTT通信】注册连接回调：当客户端与 Broker 建立连接后自动调用 on_connect
mqttc.on_connect = on_connect
# 【MQTT通信】注册消息接收回调：当收到订阅主题的消息时自动调用 on_message
mqttc.on_message = on_message
# 【MQTT通信】注册发布回调：当消息成功发出后自动调用 on_publish
mqttc.on_publish = on_publish
# 【MQTT通信】注册订阅回调：当订阅主题成功后自动调用 on_subscribe
mqttc.on_subscribe = on_subscribe

# 【MQTT通信】连接到本地 MQTT Broker（localhost:1883）
# keepalive=60：每 60 秒发送一次心跳包，保持连接活跃
mqttc.connect("localhost", 1883, keepalive=60)
rc = 0

current_dir = dirname(__file__)

#objects=[70,220,120,50] #person:70, cars:220, motorcycle:120, dogs:50
# 【硬件相关】最终生效的 objects 列表：person=300（上方的定义被此行覆盖）
objects=[300,220,120,50] #person:70, cars:220, motorcycle:120, dogs:50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set up model
model = Darknet(current_dir+"/config/yolov3.cfg", img_size=416).to(device)
model.load_darknet_weights(current_dir+"/weights/yolov3.weights")
model.eval()  # Set in evaluation mode
classes = load_classes(current_dir+"/data/coco.names")  # Extracts class labels from file

video_capture = cv2.VideoCapture(0)

# ============================================================================
# 【MQTT通信】MQTT 回调函数定义
# 以下四个函数为 paho-mqtt 的标准回调接口，分别处理连接、消息接收、发布和订阅事件
# ============================================================================

# 【MQTT通信】on_connect — 连接成功回调
# 参数 rc (Return Code) 含义：
#   0 = 连接成功
#   1 = 协议版本错误
#   2 = 客户端标识符被拒
#   3 = 服务器不可用
#   4 = 用户名或密码错误
#   5 = 未授权
def on_connect(client, userdata, flags, rc):
    print("Connection returned result: " + str(rc) )
    #client.subscribe("#" , 1 ) # Wild Card

# 【MQTT通信】on_message — 消息接收回调
# 当 Broker 向本客户端推送消息时触发
# msg.topic：消息所属主题名称
# msg.payload：消息体（原始字节），ESP32 可通过此通道向 Jetson 回传指令
# This function trigger every time we receive a message from the platform
def on_message(client, userdata, msg):
    print("topic: "+msg.topic)
    print("payload: "+str(msg.payload))
    
# 【MQTT通信】on_publish — 发布成功回调
# mid (Message ID)：消息的唯一标识符，用于追踪消息是否送达
# This function trigger when we publish  
def on_publish(client, obj, mid):
    print("mid: " + str(mid))
    
# 【MQTT通信】on_subscribe — 订阅成功回调
# mid：订阅请求的消息 ID
# granted_qos：Broker 授予的 QoS 等级列表（0=最多一次, 1=至少一次, 2=仅一次）
# This function trigger when we subscribe to a new topic  
def on_subscribe(client, obj, mid, granted_qos):
    print("Subscribed: " + str(mid) + " " + str(granted_qos))

# ============================================================================
# 【项目主线】主循环：逐帧读取 → YOLO 推理 → NMS → 选最近目标 → 通过 MQTT 发布至 ESP32 → 显示
# ============================================================================
while 1:
    ret, frame = video_capture.read()
    cv2.imwrite(current_dir+'/temp-img/test.jpg',frame) 
    distance=100000
    distancemem=100000
    labelmem=""
    labelmod=""
    pos=""
    imgs = []  # Stores image paths
    img_detections = []  # Stores detections for each image index

    dataloader = DataLoader(
        ImageFolder(current_dir+"/temp-img", img_size=416),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    
    Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    
    for batch_i, (img_paths, input_imgs) in enumerate(dataloader):
        # Configure input
        input_imgs = Variable(input_imgs.type(Tensor))
    
        # Get detections
        with torch.no_grad():
            detections = model(input_imgs)
            detections = non_max_suppression(detections, 0.8, 0.4)
    
        imgs.extend(img_paths)
        img_detections.extend(detections)
        
    # Iterate through images and save plot of detections
    for img_i, (path, detections) in enumerate(zip(imgs, img_detections)):
    
        img = np.array(Image.open(path))
        imag = cv2.imread(path)
        (H, W) = imag.shape[:2]
        
        # Draw bounding boxes and labels of detections
        if detections is not None:
            # Rescale boxes to original image
            detections = rescale_boxes(detections, 416, img.shape[:2])
            for x1, y1, x2, y2, conf, cls_conf, cls_pred in detections:
                if(x1>5000 or y2>5000 or y1>5000 or x2>5000):
                    # False Detection Low-Pass Filter
                    break
                #print((x1+((x2-x1)/2)).item()-100)

                add=" "
                
                # 【状态判断】左右位置判断：以图像中轴线 W/2 为界
                # pos="1" 表示目标在图像左侧，pos="0" 表示目标在图像右侧
                # 此 pos 值将编码进 MQTT 消息，供 ESP32 端解析
                if((W/2)<(x1+((x2-x1)/2)).item()):
                    pos="1"
                    add=add+"left "
                else:
                    pos="0"
                    add=add+"right "
                i=0
                # 【状态判断】根据检测类别选择对应的 check 系数和 MQTT 编码前缀
                # labelmem 格式：类别码(m/p/c/d) + 位置码(0/1)
                # 例如 "m1" = 摩托车在左侧, "p0" = 行人在右侧
                if(classes[int(cls_pred)]=="motorbike"):
                    i=i+1
                    check=objects[2]
                    labelmem="m"+pos
                elif(classes[int(cls_pred)]=="dog"):
                    i=i+2
                    check=objects[3]
                    labelmem="d"+pos
                elif(classes[int(cls_pred)]=="person"):
                    i=i+3
                    check=objects[0]
                    labelmem="p"+pos
                elif(classes[int(cls_pred)]=="car"):
                    i=i+4
                    check=objects[1]
                    labelmem="c"+pos
                else:
                    i=i+5
                    check = 1000000
                COLORS1 = int(254 * math.sin(i))
                COLORS2 = int(254 * math.sin(i+1))
                COLORS3 = int(254 * math.sin(i+2))
                color= (COLORS1,COLORS2,COLORS3)
                # 【距离估计】核心公式：distance = (check × 16) / (19 × (x2 / W))
                # check 为类别相关经验系数，W 为图像宽度，x2 为检测框右边界坐标
                # 距离越小表示目标越近
                distance=(check*16)/(19*(x2.item()/W))
                # 【状态判断】筛选最近目标：仅在距离 < 300 单位内比较
                # 与笔记本版本不同，Jetson 版本只需跟踪"最近且足够近"的一个目标
                if(distancemem>distance):
                    if(300>distance):
                        distancemem=distance
                        labelmod = labelmem
                        add=add+"close "
                # Create a Rectangle patch
                cv2.rectangle(imag, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(imag, classes[int(cls_pred)]+add,(int(x1), int(y1)-20), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
    
    # ========================================================================
    # 【MQTT通信】将最近目标的 labelmod 编码通过 MQTT 发布至 ESP32
    # topic: "inTopic" — ESP32 端订阅此主题以接收检测结果
    # payload: labelmod 字符串，格式为：
    #   首字符 = 目标类别（m=摩托车, p=行人, c=汽车, d=狗）
    #   尾字符 = 位置（"0"=右侧, "1"=左侧）
    #   示例："m1" 表示左侧有摩托车, "p0" 表示右侧有行人
    #   若未检测到任何 300 单位内的目标，labelmod 为空字符串 ""
    #
    # 【ESP32 端解析方式】ESP32 订阅 "inTopic" 后，收到消息即解析：
    #   labelmod[0] → 类别码，决定 LED 颜色 / 蜂鸣器频率
    #   labelmod[1] → 位置码，决定震动电机左/右
    # 与笔记本版本的区别：笔记本版本不发送 MQTT，仅在屏幕显示；
    # Jetson 版本额外通过 MQTT 将结果下发给 ESP32 做触觉/听觉反馈
    # ========================================================================
    mqttc.publish('inTopic', labelmod)
    img = imag
    scale_percent = 100 # percent of original size
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    dim = (width, height)
    # resize image
    resized = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
    cv2.imwrite(current_dir+'/temp-img-disp/display.jpg',resized) 
    img = cv2.imread(current_dir+'/temp-img-disp/display.jpg')
    cv2.imshow('image',img) 
    k = cv2.waitKey(30) & 0xff
