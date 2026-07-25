# ============================================================
# 文件：Drowsiness/notebook.py
# 文件用途：疲劳/分心检测主程序
#          通过摄像头实时检测驾驶员眼睛状态
#          判断是否疲劳（闭眼超过 1.5 秒）或分心（视线离开超过 3 秒）
#          触发声音报警
#
# 上游输入：USB 摄像头实时图像（VideoCapture(0)）
# 下游输出：OpenCV 窗口显示（含人脸框、眼睛框、状态文字）
#          VLC 播放 alarm.mp3 报警音频
#
# 主要依赖：cv2 (OpenCV), torch, PIL, vlc, threading, model.py, grad_cam.py
#
# 数据流链路：
#   摄像头帧 → 写临时文件 → preprocess()
#     → Haar Cascade 人脸检测 → 眼睛 ROI 提取 → 灰度 + resize(24×24) → Tensor
#     → drow() 每帧加载模型 → eye_status() BackPropagation 推理
#     → 时间阈值判断 → 声音报警 + 窗口显示
#
# 运行入口：python notebook.py（必须在 Drowsiness/ 目录下执行）
# 适用环境：普通电脑和 Jetson 通用
#
# 阅读前提：应先理解 model.py 的模型结构，再阅读本文件的管线逻辑
# ============================================================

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

# 【兼容性风险】dirname(__file__) 在脚本直接运行时获取脚本所在目录
# 这意味着必须在 Drowsiness/ 目录下运行本脚本，否则模型路径会错误
current_dir = dirname(__file__)

# 【报警输出】报警音频文件路径
file = 'alarm.mp3'
# 【线程】在模块级别创建 VLC 播放器实例
# 注意：vlc 实例在主线程启动前就已创建，可能导致某些平台上初始化时序问题
p = vlc.MediaPlayer(current_dir+'/'+file)

# ============================================================
# 四个全局时间变量用于状态跟踪
# timebasedrow: 上次检测到眼睛的时间基准
# timebasedis: 上次检测到闭眼的时间基准
# timerundrow: 当前"未检测到眼睛"的累计起始时间
# timerundis: 当前"闭眼状态"的累计起始时间
# ============================================================
timebasedrow= time.time()
timebasedis= time.time()
timerundrow= time.time()
timerundis= time.time()

# 【模型加载】Haar Cascade 分类器加载（一次性，在模块导入时）
# 人脸检测：定位驾驶员面部
face_cascade = cv2.CascadeClassifier(current_dir+'/haar_models/haarcascade_frontalface_default.xml')
# 眼睛检测：在面部 ROI 内定位眼睛
eye_cascade = cv2.CascadeClassifier(current_dir+'/haar_models/haarcascade_eye.xml') 
# 模型文件名（位于 Model/ 目录下）
MyModel="BlinkModel.t7"

# 【预处理】模型输入尺寸：24×24 像素灰度图
shape = (24,24)
# 【模型推理】模型输出类别：Close（闭眼）/ Open（睁眼）
classes = [
    'Close',
    'Open',
]

# 全局变量：eyess 存储当前帧检测到的所有眼睛数据
# 每个元素是 [Tensor, raw_eye_image, face_image]
eyess=[]
# 全局变量：cface 标记当前帧是否检测到人脸 (1=有脸, 0=无脸)
cface=0
        
def preprocess(image_path):
    """
    【预处理】图像预处理函数
    参数：
        image_path: dict {'path': str} — 包含图像文件路径
    副作用：
        - 读取磁盘图像文件
        - 修改全局变量 eyess 和 cface
        - 写入 temp-images/display.jpg（带检测框的结果图）
    输入数据形状：原始摄像头帧 (H, W, 3) BGR
    处理步骤：
        1. Haar Cascade 人脸检测（scaleFactor=1.1, minNeighbors=5）
        2. 在人脸 ROI 中检测眼睛（scaleFactor=1.3, 敏感度=20）
        3. 每只眼睛：裁剪 → resize 24×24 → 转灰度 → ToTensor
        4. 将结果追加到全局 eyess 列表
    返回：无（通过全局变量 eyess 和 cface 传递结果）
    """
    global cface
    transform_test = transforms.Compose([
        transforms.ToTensor()
    ])
    image = cv2.imread(image_path['path'])    
    # 【项目主线】步骤 1：人脸检测
    faces = face_cascade.detectMultiScale(
        image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(1, 1),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) == 0:
        ...  # 无操作：未检测到人脸时不做任何处理
    else:
        cface=1  # 标记检测到人脸
        (x, y, w, h) = faces[0]
        # 提取人脸区域 ROI
        face = image[y:y + h, x:x + w]
        # 在原图上绘制人脸框（黄色）
        cv2.rectangle(image,(x,y),(x+w,y+h),(255,255,0),2)
        roi_color = image[y:y+h, x:x+w]
        """
        Depending on the quality of your camera, this number can vary 
        between 10 and 40, since this is the "sensitivity" to detect the eyes.
        """
        # 【状态判断】眼睛检测敏感度：值越小越严格（容易漏检）
        # 值越大越宽松（容易误检）。20 是推荐默认值
        sensi=20
        # 在人脸 ROI 中检测眼睛
        eyes = eye_cascade.detectMultiScale(face,1.3, sensi) 
        i=0
        for (ex,ey,ew,eh) in eyes:
            (x, y, w, h) = eyes[i]
            # 在人脸 ROI 上绘制眼睛框（绿色）
            cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)
            # 裁剪眼睛区域、resize 到 24×24、转灰度、转 Tensor
            eye = face[y:y + h, x:x + w]
            eye = cv2.resize(eye, shape)
            # 追加到全局 eyess 列表：
            # [预处理后的Tensor, 原始眼睛图像, 48×48 缩放后的人脸(用于显示)]
            eyess.append([transform_test(Image.fromarray(eye).convert('L')), eye, cv2.resize(face, (48,48))])
            i=i+1
    # 【输出】保存带检测框的结果图像，供显示线程使用
    cv2.imwrite(current_dir+'/temp-images/display.jpg',image) 
    

def eye_status(image, name, net):
    """
    【模型推理】单只眼睛状态推理
    参数：
        image: dict — 包含 'eye' 键，值为预处理后的 Tensor
        name: str — 键名（固定为 'eye'）
        net: nn.Module — 已加载权重的模型实例
    返回：
        str — 'Close' 或 'Open'
    输入数据形状：image['eye'] = Tensor (1, 24, 24) 灰度图
    注意：使用 BackPropagation（而非简单的 model.forward()）进行推理
          BackPropagation 会执行前向传播并返回概率排序结果
    """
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
    """
    【项目主线】单帧处理入口
    参数：
        imag: str — 图像文件路径
        modl: str — 模型文件名
    调用 drow() 执行完整的一帧检测
    """
    drow(images=[{'path': imag, 'eye': (0,0,0,0)}],model_name=modl)

def drow(images, model_name):
    """
    【项目主线】核心检测逻辑
    参数：
        images: list[dict] — 图像列表，每项含 'path' 和 'eye' 键
        model_name: str — 模型文件名
    副作用：
        - 【潜在问题】每帧都重新加载模型！model.Model() 和 torch.load() 在每帧执行
        - 修改全局变量 eyess, cface, timebasedrow/is, timerundrow/is
        - 写入 temp-images/display.jpg（带状态标注）
        - 控制 VLC 播放器（播放/停止报警音 p.play()/p.stop()）
    返回：无
    """
    global eyess
    global cface
    global timebasedrow
    global timebasedis
    global timerundrow
    global timerundis
    # 【模型加载】【潜在问题】每帧都创建新模型实例并加载权重！
    # 这会导致 CPU 上每帧耗时 2-5 秒，严重影响实时性
    # 当前阶段暂不修改，以保持原项目行为
    net = model.Model(num_classes=len(classes))
    checkpoint = torch.load(os.path.join(current_dir+'/model', model_name), map_location=torch.device('cpu'))
    net.load_state_dict(checkpoint['net'])
    net.eval()
    
    flag =1
    status=""
    for i, image in enumerate(images):
        if(flag):
            # 【预处理】执行人脸检测和眼睛 ROI 提取
            preprocess(image)
            flag=0
        # 【状态判断】情况 1：没有检测到人脸
        if cface==0:
            image = cv2.imread(current_dir+"/temp-images/display.jpg")
            image = cv2.putText(image, 'No face Detected', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            cv2.imwrite(current_dir+'/temp-images/display.jpg',image)
            # 重置所有计时器
            timebasedrow= time.time()
            timebasedis= time.time()
            timerundrow= time.time()
            timerundis= time.time()
        # 【状态判断】情况 2：检测到眼睛
        elif(len(eyess)!=0):
            eye, eye_raw , face = eyess[i]
            image['eye'] = eye
            image['raw'] = eye_raw
            image['face'] = face
            # 更新"检测到眼睛"的时间基准
            timebasedrow= time.time()
            timerundrow= time.time()
            for index, image in enumerate(images):
                # 【模型推理】判断眼睛开闭状态
                status = eye_status(image, 'eye', net)
                if(status =="Close"):
                    # 【状态判断】闭眼计时：从 timebasedis 开始累计
                    timerundis= time.time()
                    # 【状态判断】阈值 1.5 秒：连续闭眼超过此值标记为"分心"
                    if((timerundis-timebasedis)>1.5):
                        image = cv2.imread(current_dir+'/temp-images/display.jpg')
                        image = cv2.putText(image, 'Distracted', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
                        cv2.imwrite(current_dir+'/temp-images/display.jpg',image)
                        # 【报警输出】如果报警音未在播放，开始播放
                        if(not(p.is_playing())):
                            p.play()
                else:
                    # 眼睛睁开：停止报警
                    p.stop()        
        # 【状态判断】情况 3：检测到人脸但没有检测到眼睛（可能是低头或看手机）
        else:
            timerundrow= time.time()
            # 阈值 3 秒：视线离开超过此值标记为"疲劳"
            if((timerundrow-timebasedrow)>3):
                if(not(p.is_playing())):
                    # 【报警输出】播放报警音
                    p.play()
                image = cv2.imread(current_dir+'/temp-images/display.jpg')
                image = cv2.putText(image, 'Drowsy', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.imwrite(current_dir+'/temp-images/display.jpg',image)

def main():
    """
    【线程】【项目主线】主检测线程
    循环：读取摄像头帧 → 写临时文件 → 调用 func() 执行检测
    【潜在问题】while 1 无限循环无法正常退出
    【潜在问题】ret 值未检查，摄像头断开后继续读取空帧
    访问全局变量：eyess, cface
    """
    while 1:
        global eyess
        global cface    
        eyess=[]   # 每帧清空眼睛列表
        cface=0    # 每帧重置人脸标志
        ret, img = cap.read()   # 【输入】读取摄像头帧
        cv2.imwrite(current_dir+'/temp-images/img.jpg',img) 
        func(current_dir+'/temp-images/img.jpg',MyModel)
    
def disp():
    """
    【线程】显示线程
    循环显示 temp-images/display.jpg（由 main 线程写入）
    【潜在问题】while 1 无限循环无法正常退出
    【潜在问题】imshow 窗口名使用了路径字符串，可能导致窗口名异常
    """
    while 1:
        try:
            img = cv2.imread(current_dir+'/temp-images/display.jpg')
            cv2.imshow(current_dir+'/temp-images/image',img)
            k = cv2.waitKey(30) & 0xff
        except:
            ...

# 【输入】打开默认摄像头（编号 0）
cap = cv2.VideoCapture(0)
# 初始化时间变量
timebasedrow= time.time()
timebasedis= time.time()
timerundrow= time.time()
timerundis= time.time()
        
# 【线程】创建两个线程：
#   disp  — 显示线程（读取并显示结果图）
#   main  — 检测线程（摄像头采集 + 模型推理 + 状态判断）
d = threading.Thread(target=disp, name='disp')
m = threading.Thread(target=main, name='main')

# 【项目主线】启动两个线程
d.start()
m.start()
