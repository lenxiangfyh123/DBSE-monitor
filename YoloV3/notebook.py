# ============================================================================
# 【项目主线】文件：notebook.py — YOLOv3 实时目标检测与距离估计主程序
#
# 【输入】摄像头实时视频流（cv2.VideoCapture(0)，本机摄像头）
# 【输出】带检测框、距离标签和左右位置标注的实时画面窗口，同时将处理后的帧写入
#         temp-img-disp/disp.jpg 供外部读取
# 【主要依赖】torch, torchvision, cv2 (OpenCV), numpy, PIL, utils (自定义), models (Darknet)
# 【运行方式】直接 python notebook.py（需在当前目录下配置好 config/yolov3.cfg、
#            weights/yolov3.weights、data/coco.names 以及 temp-img/ 和 temp-img-disp/ 目录）
# 【运行平台】笔记本电脑（使用 cv2.VideoCapture(0) 调本机摄像头，非 Jetson CSI 接口）
# 【阅读顺序】先看文件头 → 模型加载 → 主循环 → 距离估计 → NMS 后处理
# ============================================================================

import cv2
import numpy as np
import torch
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from utils import utils
from models import Darknet
from utils.datasets import ImageFolder
from os.path import dirname, join

# 【潜在问题】缺少 import time，但第 36 行使用了 time.time()，运行时会报 NameError
# 当前阶段暂不修改，以保持原项目行为

# 【预处理】获取当前脚本所在目录，后续所有路径都基于此目录拼接
current_dir = dirname(__file__)

# 【预处理】加载 COCO 数据集类别名称列表（80 个类别）
classes = utils.load_classes(current_dir+'/data/coco.names')
# 【模型加载】判断是否有 GPU 可用，选择对应的 Tensor 类型
Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor

# ============================================================================
# 【模型加载】构建 Darknet 模型并加载 YOLOv3 预训练权重
# ============================================================================

# 加载模型
# 设置模型结构和预训练权重
model = Darknet(current_dir+'/config/yolov3.cfg', img_size=416)
model.load_darknet_weights(current_dir+'/weights/yolov3.weights')
# 【模型推理】切换到 eval 模式，关闭 dropout / BN 训练行为
model.eval()
print("模型加载成功")

# 【预处理】输入图像尺寸（正方形，416×416），与 cfg 中的 img_size 一致
image_size=416
# 【预处理】构建 DataLoader：从 temp-img/ 目录读取单张图像，batch_size=1
dataloader = DataLoader(
    ImageFolder(current_dir+'/temp-img', img_size=image_size),
    batch_size=1,
    shuffle=False,
)

# ============================================================================
# 【项目主线】相机参数 — 各类别对应的距离估计基准系数 check
# person=300, car=220, motorcycle=120, bus=130, dog=50
# 该系数用于距离公式：distance = (check * 16) / (19 * (bbox_width / 640))
# 系数越大，同等框宽下估计距离越远（单位：米）
# ============================================================================
checkp=300
checkc=220
checkm=120
checkb=130
checkd=50

# 【输入】打开本机摄像头（索引 0），注：非 Jetson 的 gstreamer 接口
cap = cv2.VideoCapture(0)

# ============================================================================
# 【项目主线】主循环：逐帧读取 → 保存为临时图片 → DataLoader 加载 → 模型推理 → NMS → 绘制
# ============================================================================
while 1:
    # 【输入】记录帧起始时间，用于计算 FPS
    prev_time = time.time()
    # 【输入】从摄像头读取一帧
    ret, img = cap.read()
    # 【预处理】OpenCV 默认 BGR，转为 RGB 供 YOLO 模型处理
    img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # 【预处理】将当前帧写入 temp-img/frame.jpg，供 DataLoader 的 ImageFolder 读取
    cv2.imwrite(current_dir+'/temp-img/frame.jpg', img)

    # 【项目主线】遍历 DataLoader（实际只有 1 个 batch，batch_size=1）
    for batch_i, (img_path, input_img) in enumerate(dataloader):
        # 配置输入，根据需要请调整此形状
        # 【模型推理】将图像张量包装为 Variable 并转移到 GPU/CPU
        input_img = Variable(input_img.type(Tensor))
        # 获取检测结果
        # 【模型推理】执行前向推理，禁用梯度计算以节省显存
        with torch.no_grad():
            detections = model(input_img)
            # 【后处理】NMS 非极大值抑制：conf_thres=0.5, nms_thres=0.4
            detections = utils.non_max_suppression(detections, 0.5, 0.4)
        break

    # 【状态判断】计算推理耗时与 FPS
    current_time = time.time()
    inference_time = current_time - prev_time
    fps = 1.0/inference_time

    # 【后处理】提取检测结果：detections 是 batch 列表，取第一个（唯一）元素
    if detections[0] is not None:
        detection = detections[0]
    # 【后处理】统计当前帧中出现的唯一类别数量
    unique_labels = detection[:, -1].cpu().unique()
    n_cls_preds = len(unique_labels)

    # ========================================================================
    # 【项目主线】遍历每个检测框，逐框绘制并估计距离
    # 检测结果格式：[x1, y1, x2, y2, conf, cls_conf, cls_pred]
    # ========================================================================
    for x1, y1, x2, y2, conf, cls_conf, cls_pred in detection:
        # 【后处理】将 GPU 上的坐标转回 CPU 标量
        x1 = (x1.cpu().item())
        x2 = (x2.cpu().item())
        y1 = (y1.cpu().item())
        y2 = (y2.cpu().item())

        # 距离左右位置判断
        # 【后处理】异常坐标过滤：坐标值超 5000 视为无效检测，跳过
        if(x1>5000 or y1>5000 or x2>5000 or y2>5000):
            break
        # 【后处理】负坐标过滤：负值视为无效检测，跳过
        if(x1<0 or y1<0 or x2<0 or y2<0):
            break
        # 【后处理】仅当四个坐标均非零时才进行后续处理
        if(x1!=0 and x2!=0 and y1!=0 and y2!=0):
            # 【距离估计】图像宽度 W=640（硬编码，与摄像头采集分辨率一致）
            W=640
            # 【后处理】计算检测框中心 x 坐标，用于判断左右位置
            center = (x1+x2)/2
            # 【状态判断】左 / 中 / 右 三分法位置判断
            if(center<W/3):
                pos = 'left'
            elif(center>W*2/3):
                pos = 'right'
            else:
                pos='center'

            # 【后处理】根据类别索引获取类别名称
            cls = classes[int(cls_pred.cpu().item())]
            # 【报警输出】打印检测信息到控制台
            print("\t+ Label: %s, coords: (%.2f, %.2f), (%.2f, %.2f) position: %s" % (cls, x1, y1, x2, y2, pos))

            # ================================================================
            # 【项目主线】根据目标类别选择距离估计基准系数 check，并绘制对应颜色边框
            # ================================================================
            if(cls=='person'):
                check=checkp
                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,0,255),3)
            if(cls=='car'):
                check=checkc
                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,0,255),3)
            if(cls=='motorcycle'):
                check=checkm
                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,255),3)
            if(cls=='bus'):
                check=checkb
                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,0,255),3)
            if(cls=='dog'):
                check=checkd
                cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,255,0),3)

            # 【潜在问题】如果检测到非 person/car/motorcycle/bus/dog 的类别（如 truck、bicycle 等），
            # 变量 check 未定义，会导致下方距离计算报 NameError
            # 当前阶段暂不修改，以保持原项目行为

            # 距离估计
            # 【距离估计】核心公式：distance = (check × 16) / (19 × (框宽 / W))
            # 其中 check 为类别相关经验系数，W=640，框宽 = x2 - x1（但这里仅用 x2/W 近似）
            # 【潜在问题】距离公式中使用 x2.item()/W 而非 (x2-x1)/W（框宽/图像宽），
            # x2 是右边界而非宽度，当目标偏右时距离计算会偏小
            # 当前阶段暂不修改，以保持原项目行为
            distance=(check*16)/(19*(x2.item()/W))
            # 【报警输出】距离小于 3 米时附加 'DNG'（Danger）警告标识
            if(distance<3):
                cv2.putText(img, cls+":"+str(distance)[:4]+'m,DNG', (int(x1), int(y1-20)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
            else:
                cv2.putText(img, cls+":"+str(distance)[:4]+'m', (int(x1), int(y1-20)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

            # 【输出】将标注后的图像保存到 temp-img-disp/disp.jpg，供外部程序读取
            cv2.imwrite(current_dir+'/temp-img-disp/disp.jpg',img)

    # 【输出】从磁盘重新读取标注结果图像并显示
    img = cv2.imread(current_dir+'/temp-img-disp/disp.jpg')
    cv2.imshow('frame', img)
    # 【线程】等待 30ms，同时也是按键检测，按任意键不会退出（未处理返回值）
    cv2.waitKey(30)
