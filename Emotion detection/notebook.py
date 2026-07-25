# ============================================================
# 文件：Emotion detection/notebook.py
# 文件用途：情绪检测主程序
#          通过摄像头捕捉人脸，识别驾驶员情绪（7 类）
#          根据情绪自动从预设播放列表中切换音乐
#
# 上游输入：USB 摄像头实时图像（VideoCapture(0)）
# 下游输出：OpenCV 窗口显示（含情绪标签、概率条形图）
#          VLC 播放对应情绪的音乐
#          写入 label 文件作为线程间通信
#
# 主要依赖：cv2 (OpenCV), torch, PIL, vlc, threading, pickle, model.py, grad_cam.py
#
# 数据流链路：
#   摄像头帧 → 写临时文件 → detect_emotion()
#     → Haar Cascade 人脸检测 → 人脸裁剪 → 灰度 + resize(48×48) → Tensor
#     → CNN 模型推理 → 7 类情绪分类
#     → 10 秒情绪累计窗口 → 音乐切换
#
# 运行入口：python notebook.py（必须在 Emotion detection/ 目录下执行）
# 适用环境：普通电脑和 Jetson 通用
#
# 阅读前提：应先理解 model.py（与 Drowsiness/model.py 结构相同）
#          再理解 threads 和情绪映射逻辑
# ============================================================

import cv2
import torch.hub
import os
import model
from PIL import Image
from torchvision import transforms
from visualize.grad_cam import BackPropagation
import time 
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import threading
import vlc
import glob
import random
import pickle as pkl
from os.path import dirname, join

current_dir = dirname(__file__)

# 【预处理】模型输入尺寸：48×48 灰度图
shape_x = 48
shape_y = 48
# 人脸检测器
face_cascade = cv2.CascadeClassifier(current_dir+'/visualize/haarcascade_frontalface_default.xml')

def detect_emotion():
    """
    【线程】【项目主线】情绪检测线程
    循环：读取摄像头 → 人脸检测 → 模型推理 → 写入结果文件
    【潜在问题】每帧都重新加载模型！model.Model() 和 torch.load() 在循环内
    【潜在问题】while 1 无限循环无法正常退出
    【潜在问题】ret 值未检查，摄像头断开后继续读取空帧
    """
    classes = ['Angry','Disgust','Fear','Happy','Sad','Surprised','Neutral']
    cap = cv2.VideoCapture(0)   # 【输入】摄像头
    while 1:
        # 【模型加载】【潜在问题】每帧都重新创建模型和加载权重
        # 这会导致 CPU 上每帧耗时 2-5 秒，严重影响实时性
        net = model.Model(num_classes=len(classes))
        checkpoint = torch.load(os.path.join(current_dir+'/model', 'emotions.t7'), map_location=torch.device('cpu'))
        net.load_state_dict(checkpoint['net'])
        
        ret, img = cap.read()   # 【输入】读取帧
        # 灰度转换用于人脸检测
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
        # 人脸检测
        faces = face_cascade.detectMultiScale(gray) 
        for (x,y,w,h) in faces: 
            # 绘制人脸框
            cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2) 
            # 【预处理】裁剪人脸区域 → resize 48×48 → 灰度 → ToTensor
            face = img[y:y+h,x:x+w]
            face = cv2.resize(face,(shape_x,shape_y)) 
            face = cv2.cvtColor(face, cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(current_dir+'/temp-images/img.jpg',face)
            image = mpimg.imread(current_dir+'/temp-images/img.jpg') 
            image = transforms.ToTensor()(image)
            image = Image.fromarray(face)
            image = transforms.ToTensor()[0](image.convert('L'))
            # 添加 batch 维度：(48,48) → (1,1,48,48)
            image = image.unsqueeze(0)
            # 确保是 FloatTensor（兼容 GPU/CPU）
            image = image.float()
            image = torch.stack([image])
            # 【模型推理】使用 BackPropagation 进行推理
            bp = BackPropagation(model=net)
            probs, ids = bp.forward(image)
            actual_status = ids[:, 0]
            prob = probs.data[:, 0]
            if actual_status!=0:
                prob = probs.data[:,1]
            # 在图像上绘制检测框和情绪标签
            font = cv2.FONT_HERSHEY_SIMPLEX 
            org = (50, 50) 
            fontScale = 1
            color = (255, 0, 0) 
            thickness = 2
            imagea = cv2.putText(img, classes[actual_status.data], org, font, fontScale, color, thickness, cv2.LINE_AA)
            # 【线程】写入 label 文件供 music() 线程读取（线程间通信）
            # 【潜在问题】pickle 文件不加锁，多线程并发可能导致数据损坏
            with open('label','wb') as f:
                pkl.dump(classes[actual_status.data],f)
            cv2.imwrite(current_dir+'/temp-images/img.jpg',imagea)
            # 【潜在问题】imshow 窗口名使用了路径字符串
            cv2.imshow(current_dir+'/temp-images/img.jpg',imagea)
            k = cv2.waitKey(30) & 0xff
            if k == 27:
                break
        if k == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

def music():
    """
    【线程】【报警输出】音乐播放线程
    循环：每 10 秒读取一次情绪标签 → 切换到对应播放列表
    情绪映射：
        - Angry  → music/Chill/   （安抚音乐）
        - Sad    → music/Happy/   （快乐音乐）
        - Happy/Neutral → music/Favs/ （收藏音乐）
        - 其他   → 不切换
    【潜在问题】while 1 无限循环无法正常退出
    """
    while 1:
        count =10
        # 10 秒情绪累计窗口：连续 10 帧保持同情绪才切换
        while count!=0:
            try:
                # 【潜在问题】读取无锁的 pickle 文件可能失败
                with open('label','rb') as f:
                    emo = pkl.load(f)
            except:
                ...
            if(emo=="Angry"):
                music_dir =current_dir+'/music/Chill/'
                # 保存当前播放的音乐文件名（用于确保不切到同一首）
                with open(current_dir+'/temp-music/play.mp3','rb') as f:
                    prev_song = pkl.load(f)
                # 随机选择一首音乐
                songs = glob.glob(music_dir+'/*.mp3')
                song = random.choice(songs)
                while(prev_song==song):
                    song = random.choice(songs)
                # 确保与上一首不同
                with open(current_dir+'/temp-music/play.mp3','wb') as f:
                    pkl.dump(song,f)
                # VLC 播放器
                player = vlc.MediaPlayer(song)
                if(not player.is_playing()):
                    player.play()
            elif(emo=="Sad"):
                music_dir =current_dir+'/music/Happy/'
                with open(current_dir+'/temp-music/play.mp3','rb') as f:
                    prev_song = pkl.load(f)
                songs = glob.glob(music_dir+'/*.mp3')
                song = random.choice(songs)
                while(prev_song==song):
                    song = random.choice(songs)
                with open(current_dir+'/temp-music/play.mp3','wb') as f:
                    pkl.dump(song,f)
                player = vlc.MediaPlayer(song)
                if(not player.is_playing()):
                    player.play()
            elif(emo=="Happy" or emo =="Neutral"):
                music_dir =current_dir+'/music/Favs/'
                with open(current_dir+'/temp-music/play.mp3','rb') as f:
                    prev_song = pkl.load(f)
                songs = glob.glob(music_dir+'/*.mp3')
                song = random.choice(songs)
                while(prev_song==song):
                    song = random.choice(songs)
                with open(current_dir+'/temp-music/play.mp3','wb') as f:
                    pkl.dump(song,f)
                player = vlc.MediaPlayer(song)
                if(not player.is_playing()):
                    player.play()
    count-=1

# 【线程】创建两个线程
d = threading.Thread(target=detect_emotion, name='detect_emotion')
m = threading.Thread(target=music, name='music')
# 启动两个线程
d.start()
m.start()
