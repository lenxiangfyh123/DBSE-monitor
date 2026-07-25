# =============================================================================
# 【Jetson 专版】Drowsiness 驾驶疲劳检测系统
# 本文件是基于 Drowsiness/notebook.py（笔记本版本）的 Jetson 嵌入式平台适配版。
# 相较于笔记本版本，新增以下功能模块：
#   1. I2C 加速度计（MMA7455）读取 —— 通过 smbus 读取三轴加速度数据
#   2. 碰撞检测逻辑 —— 基于加速度变化阈值（sens=30）的碰撞判断
#   3. Twilio SMS 报警 —— 碰撞时自动发送含 GPS 位置的短信
#   4. GPS 定位 —— 通过 ip-api.com 获取当前地理位置
#   5. 双线程架构 —— 主线程（眨眼检测）+ 子线程（加速度计轮询）
# =============================================================================

import cv2
import torch.hub
import os
import model
from PIL import Image
from torchvision import transforms
from grad_cam import BackPropagation
import time 
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import threading
import vlc
from os.path import dirname, join
from twilio.rest import Client  # 【外部服务】Twilio 短信 API 客户端
import urllib.request
import smbus  # 【硬件相关】Linux I2C/SMBus 接口库，用于与 MMA7455 加速度计通信
import json

# =============================================================================
# 【硬件相关】MMA7455 三轴加速度计驱动类
# 通过 I2C 总线（/dev/i2c-1）与 MMA7455 芯片通信。
# - 设备地址：0x1D（7位地址）
# - 寄存器 0x16：模式控制寄存器，写入 0x55 启用测量模式
# - 寄存器 0x10~0x15：校准偏移寄存器，初始化时全部置零
# - 寄存器 0x06/0x07/0x08：X/Y/Z 轴的 8 位测量值（有符号，需做补码转换）
# =============================================================================
class MMA7455():
    bus = smbus.SMBus(1)  # 【硬件相关】打开 I2C-1 总线（Jetson 上对应 /dev/i2c-1）
    def __init__(self):
        self.bus.write_byte_data(0x1D, 0x16, 0x55) # Setup the Mode —— 【硬件相关】设置 MMA7455 进入测量模式（0x55 = ±8g 量程）
        self.bus.write_byte_data(0x1D, 0x10, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 X 低位
        self.bus.write_byte_data(0x1D, 0x11, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 X 高位
        self.bus.write_byte_data(0x1D, 0x12, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 Y 低位
        self.bus.write_byte_data(0x1D, 0x13, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 Y 高位
        self.bus.write_byte_data(0x1D, 0x14, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 Z 低位
        self.bus.write_byte_data(0x1D, 0x15, 0) # Calibrate —— 【硬件相关】校准偏移寄存器 Z 高位
    def getValueX(self):
        return self.bus.read_byte_data(0x1D, 0x06)  # 【硬件相关】读取 X 轴加速度原始值（8 位无符号，需手动转为有符号）
    def getValueY(self):
        return self.bus.read_byte_data(0x1D, 0x07)  # 【硬件相关】读取 Y 轴加速度原始值
    def getValueZ(self):
        return self.bus.read_byte_data(0x1D, 0x08)  # 【硬件相关】读取 Z 轴加速度原始值

current_dir = dirname(__file__)

# Alarm sound file
file = 'alarm.mp3'
# Sound player start
p = vlc.MediaPlayer(current_dir+'/'+file)

timebasedrow= time.time()
timebasedis= time.time()
timerundrow= time.time()
timerundis= time.time()

face_cascade = cv2.CascadeClassifier(current_dir+'/haar_models/haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(current_dir+'/haar_models/haarcascade_eye.xml') 
MyModel="BlinkModel.t7"

shape = (24,24)
classes = [
    'Close',
    'Open',
]

eyess=[]
cface=0

# 【碰撞检测】加速度变化阈值：当任意轴加速度变化量超过 30 时判定为碰撞
# 该值对应 ±8g 量程下的灵敏度，30 ≈ 0.94g 的变化量
sens=30

# 【硬件相关】实例化 MMA7455 加速度计，此时已完成 I2C 初始化和校准
mma = MMA7455()

# Obtaining the X, Y and Z values.
# 【硬件相关】读取初始基准值（xmem/ymem/zmem）和当前值（x/y/z）
# 基准值用于后续碰撞检测中的差分比较

xmem=mma.getValueX()
ymem=mma.getValueY()
zmem=mma.getValueZ()
x = mma.getValueX()
y = mma.getValueY()
z = mma.getValueZ()

# Creating the base accelerometer values.
# 【硬件相关】8 位有符号补码转换：MMA7455 返回 0~255 的无符号字节，
# 若值 > 127 表示负数（二进制补码），需减去 256（即 255+1）得到真实有符号值

if(xmem > 127):
    xmem=xmem-255
if(ymem > 127):
    ymem=ymem-255
if(zmem > 127):
    zmem=zmem-255
if(x > 127):
    x=x-255
if(y > 127):
    y=y-255
if(z > 127):
    z=z-255

# =============================================================================
# 【外部服务】send() —— 碰撞后发送 Twilio SMS 报警短信
# 流程：
#   1. 使用 Twilio 账号凭据创建客户端
#   2. 调用 ip-api.com 免费 API 获取当前公网 IP 对应的 GPS 坐标
#   3. 拼接 Google Maps 定位链接
#   4. 通过 Twilio 发送含位置信息的 SMS 到指定手机号
#   5. 等待 10 秒后调用 stop() 停止程序
# =============================================================================
def send():
    # Your Account SID from twilio.com/console
    account_sid = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"  # 【外部服务】Twilio 账户 SID（需替换为真实值）
    # Your Auth Token from twilio.com/console
    auth_token  = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"  # 【外部服务】Twilio 认证令牌（需替换为真实值）
    client = Client(account_sid, auth_token)  # 【外部服务】创建 Twilio REST API 客户端
    phone = "+XXXXXXXXXXXX"  # 【外部服务】接收报警短信的目标手机号（需替换为真实值）
    print('crash')
    send_url = 'http://ip-api.com/json'  # 【外部服务】ip-api.com 免费 IP 定位 API（无需 API Key）
    # 【潜在问题】下面使用了 requests.get()，但文件头部只 import 了 urllib.request，并未 import requests。
    # 运行时会抛出 NameError: name 'requests' is not defined。
    # 应当改为：urllib.request.urlopen(send_url).read() 或补充 import requests。
    # 当前阶段暂不修改，以保持原项目行为
    r = requests.get(send_url)
    j = json.loads(r.text)
    text="The Driver Crash Here: "
    text+="http://maps.google.com/maps?q=loc:{},{}".format(j['lat'],j['lon'])  # 【外部服务】拼接 Google Maps 定位 URL
    print(text)
    message = client.messages.create(to=phone, from_="++XXXXXXXXXXXX",body=text)  # 【外部服务】调用 Twilio API 发送 SMS
    print(message.sid)
    time.sleep(10)  # 等待 10 秒确保 SMS 发送完成
    # 【潜在问题】stop() 函数未在本文件中定义，运行时可能抛出 NameError。
    # 当前阶段暂不修改，以保持原项目行为
    stop()
        
def preprocess(image_path):
    global cface
    transform_test = transforms.Compose([
        transforms.ToTensor()
    ])
    image = cv2.imread(image_path['path'])    
    faces = face_cascade.detectMultiScale(
        image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(1, 1),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) == 0:
        ...
    else:
        cface=1
        (x, y, w, h) = faces[0]
        face = image[y:y + h, x:x + w]
        cv2.rectangle(image,(x,y),(x+w,y+h),(255,255,0),2)
        roi_color = image[y:y+h, x:x+w]
        """
        Depending on the quality of your camera, this number can vary 
        between 10 and 40, since this is the "sensitivity" to detect the eyes.
        """
        sensi=20
        eyes = eye_cascade.detectMultiScale(face,1.3, sensi) 
        i=0
        for (ex,ey,ew,eh) in eyes:
            (x, y, w, h) = eyes[i]
            cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)
            eye = face[y:y + h, x:x + w]
            eye = cv2.resize(eye, shape)
            eyess.append([transform_test(Image.fromarray(eye).convert('L')), eye, cv2.resize(face, (48,48))])
            i=i+1
    cv2.imwrite(current_dir+'/temp-images/display.jpg',image) 
    

def eye_status(image, name, net):
    img = torch.stack([image[name]])
    bp = BackPropagation(model=net)
    probs, ids = bp.forward(img)
    actual_status = ids[:, 0]
    prob = probs.data[:, 0]
    if actual_status == 0:
        prob = probs.data[:,1]

    #print(name,classes[actual_status.data], probs.data[:,0] * 100)
    return classes[actual_status.data]

def func(imag,modl):
    drow(images=[{'path': imag, 'eye': (0,0,0,0)}],model_name=modl)

def drow(images, model_name):
    global eyess
    global cface
    global timebasedrow
    global timebasedis
    global timerundrow
    global timerundis
    net = model.Model(num_classes=len(classes))
    checkpoint = torch.load(os.path.join(current_dir+'/model', model_name), map_location=torch.device('cpu'))
    net.load_state_dict(checkpoint['net'])
    net.eval()
    
    flag =1
    status=""
    for i, image in enumerate(images):
        if(flag):
            preprocess(image)
            flag=0
        if cface==0:
            image = cv2.imread(current_dir+"/temp-images/display.jpg")
            image = cv2.putText(image, 'No face Detected', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            cv2.imwrite(current_dir+'/temp-images/display.jpg',image)
            timebasedrow= time.time()
            timebasedis= time.time()
            timerundrow= time.time()
            timerundis= time.time()
        elif(len(eyess)!=0):
            eye, eye_raw , face = eyess[i]
            image['eye'] = eye
            image['raw'] = eye_raw
            image['face'] = face
            timebasedrow= time.time()
            timerundrow= time.time()
            for index, image in enumerate(images):
                status = eye_status(image, 'eye', net)
                if(status =="Close"):
                    timerundis= time.time()
                    if((timerundis-timebasedis)>1.5):
                        image = cv2.imread(current_dir+'/temp-images/display.jpg')
                        image = cv2.putText(image, 'Distracted', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
                        cv2.imwrite(current_dir+'/temp-images/display.jpg',image)
                        if(not(p.is_playing())):
                            p.play()
                else:
                    p.stop()        
        else:
            timerundrow= time.time()
            if((timerundrow-timebasedrow)>3):
                if(not(p.is_playing())):
                    p.play()
                image = cv2.imread(current_dir+'/temp-images/display.jpg')
                image = cv2.putText(image, 'Drowsy', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.imwrite(current_dir+'/temp-images/display.jpg',image)

# 【线程】主线程入口 —— 循环读取摄像头帧并进行眨眼/疲劳检测
def main():
    while 1:
        global eyess
        global cface    
        eyess=[]
        cface=0
        ret, img = cap.read() 
        cv2.imwrite(current_dir+'/temp-images/img.jpg',img) 
        func(current_dir+'/temp-images/img.jpg',MyModel)
    
# =============================================================================
# 【硬件相关】【碰撞检测】【线程】readAccel() —— 加速度计轮询与碰撞检测线程
# 在独立子线程中循环读取 MMA7455 的三轴加速度值：
#   1. 读取原始值并做 8 位有符号补码转换（>127 则减 255）
#   2. 将当前值与基准值（xmem/ymem/zmem）比较，取绝对值
#   3. 若任意轴变化量超过阈值 sens（30），判定为碰撞，调用 send() 报警
#   4. 异常静默处理（except: ...），保证线程不因 I2C 通信错误而退出
# =============================================================================
def readAccel():
    while 1:
        try:
            x = mma.getValueX()  # 【硬件相关】读取 X 轴当前值
            y = mma.getValueY()  # 【硬件相关】读取 Y 轴当前值
            z = mma.getValueZ()  # 【硬件相关】读取 Z 轴当前值
            if(x > 127):  # 【硬件相关】X 轴补码转换
                x=x-255
            if(y > 127):  # 【硬件相关】Y 轴补码转换
                y=y-255
            if(z > 127):  # 【硬件相关】Z 轴补码转换
                z=z-255
            # Send sms if crash
            # 【碰撞检测】核心逻辑：将当前加速度值与初始基准值做差，取绝对值；
            # 若任一轴的变化超过阈值 sens（30），判定发生碰撞。
            # 使用 or 条件意味着只要有一个轴的加速度剧烈变化即触发报警，
            # 可覆盖正面碰撞（X 轴急减速）、侧面碰撞（Y 轴突变）、翻滚（Z 轴突变）等场景。
            if(abs(xmem-x)>sens or abs(ymem-y)>sens or abs(zmem-z)>sens):
                send()
                print('Crash')
        except:
            ...

cap = cv2.VideoCapture(0)
timebasedrow= time.time()
timebasedis= time.time()
timerundrow= time.time()
timerundis= time.time()
        
# 【线程】双线程架构：
#   - r 线程：readAccel，持续轮询加速度计，碰撞时触发 SMS 报警
#   - m 线程：main，持续处理摄像头帧，进行眨眼/疲劳检测
# 两个线程并行运行，互不阻塞。与笔记本版单线程相比，这是 Jetson 版的核心架构变化。
r = threading.Thread(target=readAccel, name='readAccel')
m = threading.Thread(target=main, name='main')

r.start()
m.start()
