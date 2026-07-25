# Drowsiness 模块静态检查报告

> 检查日期：2026-07-26  
> 目标环境：Windows + VSCode + CPU  
> 只读检查，未修改任何文件

---

## 一、必需文件清单

| # | 文件 | 预期路径（相对 Drowsiness/） | 存在 | 用途 | 缺失后典型报错 |
|---|------|---------------------------|------|------|--------------|
| 1 | `notebook.py` | `notebook.py` | ✅ | 主入口，摄像头+推理+报警 | — |
| 2 | `model.py` | `model.py` | ✅ | CNN 模型定义（SeparableConv2d + ResidualBlock） | `ModuleNotFoundError: No module named 'model'` |
| 3 | `grad_cam.py` | `grad_cam.py` | ✅ | BackPropagation 推理包装器（notebook.py 使用） | `ModuleNotFoundError: No module named 'grad_cam'` |
| 4 | `BlinkModel.t7` | `Model/BlinkModel.t7` | ✅ | 预训练眨眼检测模型权重 | `FileNotFoundError: .../Model/BlinkModel.t7` |
| 5 | `haarcascade_frontalface_default.xml` | `haar_models/haarcascade_frontalface_default.xml` | ✅ | OpenCV Haar Cascade 人脸检测器 | `cv2.error: ...haarcascade_frontalface_default.xml` |
| 6 | `haarcascade_eye.xml` | `haar_models/haarcascade_eye.xml` | ✅ | OpenCV Haar Cascade 眼睛检测器 | `cv2.error: ...haarcascade_eye.xml` |
| 7 | `alarm.mp3` | `alarm.mp3` | ✅ | 报警音频文件 | VLC 播放报错或静默失败 |
| 8 | `temp-images/` 目录 | `temp-images/` | ✅ | 临时图像输出目录 | `cv2.imwrite() ` 权限错误或无目录 |
| 9 | `temp-images/img.jpg` | `temp-images/img.jpg` | ✅ | 当前摄像头帧（运行时覆盖） | 首次运行无影响，后续覆盖 |

---

## 二、Python 依赖（代码实际 import）

| import 语句 | 包名 | 是否为标准库 |
|------------|------|------------|
| `import cv2` | opencv-python | ❌ |
| `import torch.hub` | torch | ❌ |
| `import os` | — | ✅ |
| `import model` | 本地 `model.py` | ✅（本地） |
| `from PIL import Image` | Pillow | ❌ |
| `from torchvision import transforms` | torchvision | ❌ |
| `from grad_cam import BackPropagation` | 本地 `grad_cam.py` | ✅（本地） |
| `import time` | — | ✅ |
| `import matplotlib.pyplot as plt` | matplotlib | ❌ |
| `import matplotlib.image as mpimg` | matplotlib | ❌ |
| `import threading` | — | ✅ |
| `import vlc` | python-vlc | ❌ |
| `from os.path import dirname, join` | — | ✅ |

> **注意**：`matplotlib` 在此模块中仅用于 `plt` 和 `mpimg`，实际 `notebook.py` 中并未直接调用 `plt.plot` 等绘图函数，但 import 语句存在。`mpimg.imread` 在 `drow()` 中未被调用（通过 `cv2.imread` 替代）。`matplotlib` 可视为弱依赖，但如果环境验证脚本中要完整测试 import，仍需安装。

---

## 三、外部系统依赖

| 系统软件 | 必须 | 说明 |
|---------|------|------|
| VLC Media Player (≥3.x) | ✅ 是 | `python-vlc` 通过 `libvlc.dll` 调用 VLC |
| USB/内置摄像头 | ✅ 是 | `cv2.VideoCapture(0)` 读取 |

---

## 四、工作目录要求

**必须在 `Drowsiness/` 目录下运行**。

原因：代码使用 `current_dir = dirname(__file__)` 获取脚本所在目录，所有资源路径均为相对路径拼接：

```python
current_dir + '/Model/BlinkModel.t7'
current_dir + '/haar_models/...'
current_dir + '/temp-images/...'
current_dir + '/alarm.mp3'
```

如果在项目根目录运行 `python Drowsiness/notebook.py`，`dirname(__file__)` 仍然是 `Drowsiness` 目录本身，**路径理论正确**。但更安全的做法是 `cd Drowsiness && python notebook.py`。

---

## 五、已知的启动阻塞点

| 阻塞点 | 说明 | 是否影响首次运行 |
|--------|------|----------------|
| VLC 未安装 | `import vlc` 失败 | ✅ 是，import 时即报错 |
| 无摄像头 | `cap.read()` 返回 `(False, None)` | ✅ 是，但不会崩溃，会写入空帧 |
| 模型每帧加载 | 性能问题，非阻塞 | 仅影响帧率 |
| 无限循环无退出键 | 只能 Ctrl+C | 需强制终止 |
| 多线程无法停止 | Ctrl+C 后线程可能残留 | 可能需关闭终端 |

---

## 六、结论

**所有必需文件均已存在，模块具备运行的基本前提。** 主要阻塞点是外部依赖（VLC）和摄像头可用性。运行前需要：

1. 安装 Python 依赖（torch, torchvision, opencv-python, Pillow, matplotlib, python-vlc）
2. 安装 VLC Media Player 系统软件
3. 确认摄像头可用
