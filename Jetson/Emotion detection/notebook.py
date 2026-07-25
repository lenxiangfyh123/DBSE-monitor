# ============================================================
# 文件：Jetson/Emotion detection/notebook.py（Jetson 版本）
# 
# 文件用途：情绪检测主程序（Jetson 移植版）
#          通过摄像头捕捉人脸，识别情绪（7 类），根据情绪自动切换音乐
# 
# 与笔记本电脑版本的差异：
#   本文件与 Emotion detection/notebook.py（笔记本版）几乎完全相同。
#   唯一值得注意的区别在于 current_dir 的获取方式：
#     - 笔记本版：current_dir = dirname(__file__)
#     - Jetson 版：current_dir = os.path.dirname(os.path.realpath(__file__))
#     后者解析符号链接，在 Jetson 环境下路径更可靠。
#   其余代码逻辑完全一致。
# 
# 上游输入：USB 摄像头实时图像（VideoCapture(0)）
# 下游输出：OpenCV 窗口显示（含情绪标签）
#          VLC 播放对应情绪的音乐
#          写入 label 文件作为线程间通信
# ============================================================

import os.path as osp
import sys
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import torch.hub
import os
import model
from PIL import Image
from torchvision import transforms
from visualize.grad_cam import BackPropagation, GradCAM,GuidedBackPropagation
import threading
import time
import vlc
from random import seed,random, randint
import pickle
from os.path import dirname, join

# 获取当前文件路径（Jetson 版使用 realpath 解析符号链接）
current_dir = os.path.dirname(os.path.realpath(__file__))

# 检测 CUDA 是否可用（Jetson 通常 GPU 可用）
torch.cuda.is_available()

# 加载 Haar Cascade 人脸检测模型
faceCascade = cv2.CascadeClassifier(current_dir+'/visualize/haarcascade_frontalface_default.xml')

# 模型输入尺寸：48×48 灰度图
shape = (48,48)

# 7 类情绪标签
classes = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Sad',
    'Surprised',
    'Neutral'
]

# 设置 GPU 为计算设备（Jetson 上一般为 cuda）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 上下文管理器：加载模型时抑制标准输出，避免刷屏
class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

# 图像预处理：人脸检测 → 裁剪/缩放 → 灰度化 → ToTensor
def preprocess(image_path):
    global faceCascade
    global shape
    transform_test = transforms.Compose([
        transforms.ToTensor()
    ])
    image = cv2.imread(image_path)
    faces = faceCascade.detectMultiScale(
        image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(1, 1),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    flag =0
    if len(faces) == 0:
        print('no face found')
        face = cv2.resize(image, shape)
    else:
        (x, y, w, h) = faces[0]
        face = image[y:y + h, x:x + w]
        face = cv2.resize(face, shape)
        flag=1

    img = Image.fromarray(face).convert('L')
    inputs = transform_test(img)
    return inputs, face, flag

# 在图像上绘制情绪标签并显示
def plotImage(path, mylabel):
    global shape
    img = cv2.imread(path)
    dimensions = img.shape
    height = img.shape[0]
    width = img.shape[1]
    cv2.putText(img, mylabel,(round(width/2)-40,height-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2, cv2.LINE_AA)
    cv2.imwrite(current_dir+'/temp-images/display.jpg',img) 
    img = cv2.imread(current_dir+'/temp-images/display.jpg')
    cv2.imshow('image',img) 
    k = cv2.waitKey(30) & 0xff

# 情绪检测核心：加载模型 → 推理 → 返回情绪标签
def detect_emotion(images, model_name):
    global classes
    global device
    flag=0
    with HiddenPrints():
        for i, image in enumerate(images):
            target, raw_image,flag = preprocess(image['path'])
            image['image'] = target
            image['raw_image'] = raw_image

        net = model.Model(num_classes=len(classes)).to(device)
        checkpoint = torch.load(os.path.join(current_dir+'/model', model_name), map_location=device)
        net.load_state_dict(checkpoint['net'])
        net.eval()
        result_images = []
    label = ""
    if(flag):
        for index, image in enumerate(images):
            with HiddenPrints():
                img = torch.stack([image['image']]).to(device)
                bp = BackPropagation(model=net)
                probs, ids = bp.forward(img)
                actual_emotion = ids[:,0]
            label = classes[actual_emotion.data]
        plotImage(image['path'],label)
    else:
        plotImage(image['path'],label)
    return label

# 初始化 label 文件（线程间通信）
with open(current_dir+"/label", "wb") as f:
    pickle.dump("", f)

# 线程1：实时情绪检测（摄像头 → 模型推理 → 写入 label）
def detection():
    global classes
    video_capture = cv2.VideoCapture(0)
    
    while 1:
        ret, frame = video_capture.read()
        cv2.imwrite(current_dir+'/temp-images/test.jpg',frame)
        detection = detect_emotion(images=[{'path': current_dir+'/temp-images/test.jpg'}],model_name='emotions.t7')
        with open(current_dir+"/label", "wb") as f:
            pickle.dump(detection, f)
        
# 线程2：根据检测到的情绪控制音乐播放
# 情绪映射：Angry→Chill/  Sad→Happy/  Happy/Neutral→Favs/
def music():
    global classes
    seed(round(random()*10))
    counter = [0,0,0,0,0,0,0]
    label=""
    # 程序启动时默认情绪为 Neutral
    status="Neutral"
    memstatus=""
    flag = 0
    entries = os.listdir(current_dir+'/music/Favs/')
    value = randint(0, len(entries)-1)
    p = vlc.MediaPlayer(current_dir+"/music/Favs/"+entries[value])
    p.play()
    while 1:
        # 大约每 10 秒检查一次情绪累计结果
        try:
            with open(current_dir+"/label", "rb") as f:
                label = pickle.load(f)
            time.sleep(1)
            y=0
            for x in classes:
                if(x==label):
                    counter[y] = counter[y] + 1
                y = y + 1 
            y=0
            for x in counter:
                if(x == 10):
                    status = classes[y]
                    counter = [0,0,0,0,0,0,0]
                    flag = 1
                    break
                y = y + 1
            
            """ 
            根据检测到的情绪随机从对应播放列表中播放歌曲：
            - Angry（愤怒）  → music/Chill/   （安抚音乐）
            - Sad（悲伤）    → music/Happy/   （快乐音乐）
            - Neutral/Happy → music/Favs/    （收藏音乐）
            若情绪未变化，继续播放当前歌曲不切换。
            """
            if((status=='Angry' and flag and status!=memstatus) or (not(p.is_playing()) and status=='Angry' and flag)):
                seed(round(random()*10))
                memstatus = status
                p.stop()
                entries = os.listdir(current_dir+'/music/Chill/')
                value = randint(0, len(entries)-1)
                p = vlc.MediaPlayer(current_dir+"/music/Chill/"+entries[value])
                p.play()
                
            elif(((status=='Neutral' or status=='Happy') and flag and status!=memstatus) or (not(p.is_playing()) and (status=='Neutral' or status=='Happy') and flag)):
                seed(round(random()*10))
                memstatus = status
                p.stop()
                entries = os.listdir(current_dir+'/music/Favs/')
                value = randint(0, len(entries)-1)
                p = vlc.MediaPlayer(current_dir+"/music/Favs/"+entries[value])
                p.play()
                
            elif((status=='Sad' and flag and status!=memstatus) or (not(p.is_playing()) and status=='Sad' and flag)):
                seed(round(random()*10))
                memstatus = status
                p.stop()
                entries = os.listdir(current_dir+'/music/Happy/')
                value = randint(0, len(entries)-1)
                p = vlc.MediaPlayer(current_dir+"/music/Happy/"+entries[value])
                p.play()
        except:
            ...
# 利用多线程并行执行检测与音乐控制
            
d = threading.Thread(target=detection, name='detection')
m = threading.Thread(target=music, name='music')

d.start()
m.start()
