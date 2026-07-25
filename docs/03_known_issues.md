# DBSE-monitor 已知问题清单

> 本表格记录了静态代码检查中发现的全部问题  
> 所有问题当前标记为"未修改"，以保持原项目行为  
> 修复方案仅为建议，实际修复前需充分测试

---

## 阻塞性问题（阻止程序正常运行）

| 编号 | 文件 | 代码位置 | 问题描述 | 可能报错 | 阻塞电脑 | 仅Jetson | 修复方案 | 状态 |
|------|------|---------|---------|---------|---------|---------|---------|------|
| B01 | `Drowsiness/notebook.py` | drow()函数内, ~L100 | 模型在每帧循环中重复创建和加载（model.Model() + torch.load()），CPU上单帧耗时2-5秒 | 程序运行极慢，看起来像卡死 | 是 | 否 | 将模型加载移出循环，在模块级别一次性加载 | 未修改 |
| B02 | `Emotion detection/notebook.py` | detect_emotion()内, ~L65 | 同上：模型每帧重复加载 | 同上 | 是 | 否 | 同上 | 未修改 |
| B03 | `Jetson/YoloV3/notebook.py` | ~L19-22 | MQTT回调函数 on_connect/on_message 在定义前被赋值给 mqttc | `NameError: name 'on_connect' is not defined` | 否 | 是 | 将回调赋值语句移到函数定义之后 | 未修改 |
| B04 | `Jetson/Drowsiness/notebook.py` | send()内, ~L137 | 使用 `requests.get()` 但未导入 `import requests` | `NameError: name 'requests' is not defined` | 否 | 是 | 添加 `import requests` | 未修改 |
| B05 | `Jetson/Drowsiness/notebook.py` | send()内, ~L147 | 调用未定义的函数 `stop()` | `NameError: name 'stop' is not defined` | 否 | 是 | 实现stop()或移除调用 | 未修改 |
| B06 | `Emotion detection/train/train.py` | ~L31 | 变量 `file_path` 未定义就被使用 | `NameError: name 'file_path' is not defined` | 仅训练 | 否 | 添加 `file_path = current_dir + '/dataset/emotions.csv'` | 未修改 |
| B07 | `YoloV3/notebook.py` | 主循环内, ~L82 | 使用 `time.time()` 但缺少 `import time` | `NameError: name 'time' is not defined` | 是 | 否 | 添加 `import time` | 未修改 |

---

## 严重问题（可能导致运行异常）

| 编号 | 文件 | 代码位置 | 问题描述 | 可能报错 | 阻塞电脑 | 仅Jetson | 修复方案 | 状态 |
|------|------|---------|---------|---------|---------|---------|---------|------|
| S01 | `Drowsiness/notebook.py` | ~L161 | cv2.imshow 窗口名使用路径字符串（含`/`），可能导致窗口名异常 | 窗口名显示为路径或无法正常显示 | 是 | 否 | 使用固定字符串如 `"Drowsiness Monitor"` | 未修改 |
| S02 | `Emotion detection/notebook.py` | ~L94 | 同上：imshow窗口名使用路径 | 同上 | 是 | 否 | 同上 | 未修改 |
| S03 | `Drowsiness/notebook.py` | main()内, ~L153 | `ret, img = cap.read()` 未检查 ret 值，摄像头断开后继续处理空帧 | cv2.imwrite 写入空图像 | 是 | 否 | 添加 `if not ret: break` 或重试 | 未修改 |
| S04 | `Emotion detection/notebook.py` | detect_emotion()内, ~L69 | 同上：未检查 ret | 同上 | 是 | 否 | 同上 | 未修改 |
| S05 | `Jetson/Drowsiness/notebook.py` | ~L91-95 | 硬编码 Twilio 凭据和电话号码为占位符（"XXXX..."） | API调用失败 | 否 | 是 | 使用环境变量或配置文件 | 未修改 |
| S06 | `YoloV3/notebook.py` | ~L75-77 | 越界检测框的 `break` 跳出 for 循环（而非 continue 跳过当前框），导致一个越界框使整帧跳过 | 漏检 | 是 | 否 | 将 `break` 改为 `continue` | 未修改 |
| S07 | `YoloV3/notebook.py` | 距离估计处 | `check` 变量仅在 person/car/motorcycle/bus/dog 分支赋值，其他类别未赋值 | `NameError: name 'check' is not defined`（检测到其他类别时） | 是 | 否 | 添加 default 值或不处理未知类别 | 未修改 |

---

## 中等问题（影响性能和稳定性）

| 编号 | 文件 | 代码位置 | 问题描述 | 可能报错 | 阻塞电脑 | 仅Jetson | 修复方案 | 状态 |
|------|------|---------|---------|---------|---------|---------|---------|------|
| M01 | `Drowsiness/notebook.py` | 全局 | 全局变量 eyess 在多线程中无锁共享（preprocess 写、drow 读） | 偶发 IndexError | 是 | 否 | 添加 `threading.Lock` 保护 | 未修改 |
| M02 | `Emotion detection/notebook.py` | 全局 | pickle 文件 `label` 无锁读写（detection写、music读） | 偶发 pickle 反序列化错误 | 是 | 否 | 使用 `threading.Lock` 或 `queue.Queue` | 未修改 |
| M03 | 全部 notebook.py | while 1 循环 | 多线程无退出标志，Ctrl+C可能留下僵尸线程 | 线程泄漏 | 是 | 是 | 添加全局 `running` 标志和 `try/finally` | 未修改 |
| M04 | `Drowsiness/notebook.py` | L20 | VLC播放器在模块导入时初始化（主线程启动前），可能导致初始化时序问题 | VLC相关错误 | 是 | 否 | 将 `p = vlc.MediaPlayer()` 移入 main() | 未修改 |
| M05 | `Emotion detection/notebook.py` | music()内 | count 变量在 while 1 内初始化为10但递减在循环外，导致无限循环 | 程序行为异常 | 是 | 否 | 将 `count-=1` 移入内层 while 循环 | 未修改 |
| M06 | `Emotion detection/notebook.py` | ~L95 | k = cv2.waitKey() 赋值但 break 逻辑在 for 循环外，ESC 按键可能不生效 | 无法正常退出 | 是 | 否 | 修正 break 逻辑位置 | 未修改 |
| M07 | `Jetson/Drowsiness/notebook.py` | readAccel()内 | sens 全局变量在模块级设置但 readAccel 中未声明 global | 可能使用局部变量 | 否 | 是 | 添加 `global sens` | 未修改 |

---

## 低优先级问题（代码质量）

| 编号 | 文件 | 代码位置 | 问题描述 | 可能报错 | 阻塞电脑 | 仅Jetson | 修复方案 | 状态 |
|------|------|---------|---------|---------|---------|---------|---------|------|
| L01 | 所有 notebook.py | 路径拼接 | `current_dir + '/path'` 在 Windows 可能产生混合路径 `C:\...\Drowsiness/path` | 取决于OS容错性 | 是 | 是 | 使用 `os.path.join()` | 未修改 |
| L02 | `YoloV3/notebook.py` | ~L75 | x1>5000 硬编码阈值对不同分辨率不适用 | 4K下过滤不掉异常检测 | 否 | 否 | 使用基于图像尺寸的比例阈值 | 未修改 |
| L03 | `YoloV3/notebook.py` | 距离估计 | 用 x2（右边界）而非 (x2-x1)（宽度）计算，目标越靠右距离越小 | 距离估计偏差 | 否 | 否 | 使用检测框宽度 | 未修改 |
| L04 | `YoloV3/utils/logger.py` | L1 | import tensorflow 但项目主要用PyTorch，混合框架 | 安装时可能冲突 | 仅训练 | 否 | 改为PyTorch版TensorBoard或移除 | 未修改 |
| L05 | `Jetson/YoloV3/notebook.py` | L17, L29 | 全局变量 objects 在不同位置有冲突定义 | 混淆 | 否 | 是 | 删除冗余定义 | 未修改 |
| L06 | 全部 notebook.py | 注释 | 原有英文注释较稀疏，部分变量含义不明确 | 无 | 否 | 否 | 已通过本次注释补充 | 未修改 |

---

## 模型和资源缺失

| 编号 | 缺失文件 | 预期路径 | 影响模块 | 说明 |
|------|---------|---------|---------|------|
| R01 | yolov3.weights | YoloV3/weights/yolov3.weights | YOLOv3 | 被.gitignore排除，需手动下载(~237MB) |
| R02 | 音频文件 | Emotion detection/music/Chill/*.mp3 等 | 情绪检测 | 共6首mp3文件，shallow clone 可能未包含 |
| R03 | Haar cascade 文件 | Drowsiness/haar_models/*.xml 等 | 疲劳检测+情绪检测 | 通常随OpenCV安装自带，但也需确认路径正确 |
