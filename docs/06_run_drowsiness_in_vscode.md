# Drowsiness 模块 — Windows + VSCode 运行指南

> 目标环境：Windows + VSCode + Python 虚拟环境 + CPU  
> 只处理疲劳检测模块，不涉及 YOLOv3 / Emotion / Jetson  
> **已验证可行**：Python 3.10 + torch 1.13.1 + numpy 1.26.4 + opencv 4.9.x

---

## 重要：依赖兼容性三角形

`torchvision 0.14.x`、`opencv-python`、`numpy` 三者存在版本互斥问题：

| 包 | 需求 | 兼容区间 |
|---|------|---------|
| torchvision 0.14.1 | 编译时 numpy 1.x | 仅 numpy 1.x |
| opencv-python 4.10+ | 需要 numpy>=2 | numpy 2.x |
| opencv-python 4.8~4.9 | numpy>=1.22 | numpy 1.x ✅ |

**结论**：三者的共存区间是 `numpy 1.24~1.26` + `opencv-python 4.8~4.9`。  
**关键操作**：numpy 和 opencv 必须在同一条 pip 命令中安装，否则 pip 会逐个解析依赖并拉到不兼容版本。

---

## PyTorch 版本兼容说明

模型文件 `BlinkModel.t7` 由旧版 PyTorch（约 1.6.0）保存。PyTorch 2.x 通常可以读取 .t7 文件，但有以下风险：

| 场景 | 兼容性 | 说明 |
|------|--------|------|
| PyTorch 1.12~1.13 | ✅ 高度兼容 | 推荐，API 变化最小 |
| PyTorch 1.6~1.11 | ✅ 完全兼容 | 原项目使用的版本范围 |
| PyTorch 2.0~2.1 | ⚠️ 通常兼容 | .t7 读取一般正常，但需实际测试 |
| PyTorch 2.2+ | ⚠️ 需验证 | API 变化可能影响 `torch.load` |

推荐两种方案：

### 方案 A：保持旧版兼容（✅ 已验证）

```powershell
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cpu
```

### 方案 B：尝试较新版

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

之后立即运行 `python tools/check_drowsiness_model.py` 验证。如果失败，执行：

```powershell
pip install torch==1.13.1 torchvision==0.14.1 --force-reinstall --index-url https://download.pytorch.org/whl/cpu
```

---

## 操作步骤（逐条执行）

所有命令在 **PowerShell** 中执行，工作目录为 **项目根目录** `DBSE-monitor-master/`。

### 步骤 1：创建虚拟环境

```powershell
# 确认 Python 版本（建议 3.7~3.11）
python --version

# 在项目根目录创建虚拟环境
python -m venv venv

# 如果上一步报错 "python not found"，尝试：
# py -3 -m venv venv
```

> 不会修改系统 Python，所有包安装在 `venv/` 目录下。

### 步骤 2：激活虚拟环境

```powershell
.\venv\Scripts\Activate.ps1
```

> 如果报 "无法加载文件...因为在此系统上禁止运行脚本"：
>
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```
>
> 然后再执行激活命令。

激活成功后，终端前缀会显示 `(venv)`。

### 步骤 3：升级 pip

```powershell
python -m pip install --upgrade pip
```

### 步骤 4：安装依赖

```powershell
# 方案 A（推荐，已验证）：
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cpu

# 【重要】numpy 和 opencv 必须在同一条命令中安装，防止 pip 分步解析导致版本冲突
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.10" Pillow matplotlib python-vlc
```

```powershell
# 方案 B（尝试新版）：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.10" Pillow matplotlib python-vlc
```

### 步骤 5：验证依赖版本

```powershell
python -c "import torch; print('torch', torch.__version__)"
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "import cv2; print('cv2', cv2.__version__, '|', cv2.CascadeClassifier)"
python -c "from torchvision import transforms; print('torchvision OK')"
```

期望输出示例：
```
torch 1.13.1
numpy 1.26.4
cv2 4.9.x | <class 'cv2.CascadeClassifier'>
torchvision OK
```

### 步骤 6：安装 VLC Media Player

- 下载：https://www.videolan.org/
- 安装后**重启终端**（重要）
- 验证：

```powershell
python -c "import vlc; print(vlc.libvlc_get_version().decode())"
```

### 步骤 7：VSCode 选择解释器

1. `Ctrl+Shift+P` → 输入 `Python: Select Interpreter`
2. 选择 `.\venv\Scripts\python.exe`（带 `venv` 标识的那一项）

> 不要直接双击 Python 文件运行。必须在终端中激活环境后运行脚本。

### 步骤 8：执行环境检查

```powershell
# 在项目根目录执行（不是 Drowsiness/ 下）
python tools/check_drowsiness_environment.py
```

期望看到所有项为 `[PASS]`。如有 `[FAIL]`，按提示修复。

### 步骤 9：执行模型检查

```powershell
python tools/check_drowsiness_model.py
```

期望看到 "模型准备就绪，可以运行 Drowsiness 模块。"

如果失败：
- 查看异常信息中的版本兼容提示
- 可能需要切换 PyTorch 版本（方案 A ↔ 方案 B）

### 步骤 10：启动原始程序

```powershell
# 切换到 Drowsiness 目录
cd Drowsiness

# 清理上次残留的临时文件
del temp-images\*.jpg

# 启动
python notebook.py
```

> **为什么必须 cd 到 Drowsiness/？**  
> notebook.py 使用 `current_dir = dirname(__file__)` 定位资源文件（模型、Haar Cascade、alarm.mp3）。  
> 在 Drowsiness/ 目录下运行时，`current_dir` 是该目录的绝对路径，路径拼接正确。  
> 如果在根目录运行 `python Drowsiness/notebook.py`，`current_dir` 仍然是 `.../Drowsiness`，理论上也可以，但 cd 进去更安全。

---

## 常见故障排查

### NumPy / OpenCV / torchvision 版本冲突

症状：`A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`  
或 `AttributeError: _ARRAY_API not found`

```powershell
# 一次性重新安装，锁定三个包的兼容区间
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.10" --force-reinstall
```

### 无论怎么装 numpy 都是 2.x

原因：单独执行 `pip install opencv-python` 会重新拉取 numpy 2.x。

```powershell
# 正确做法：numpy 和 opencv 必须在同一条命令中
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.10" --force-reinstall
```

---

## 运行时注意事项

### 如何停止程序

原程序使用 `while 1` 无限循环，无退出键：

- **Ctrl+C** 在终端中中断
- 如果线程未响应，再次 **Ctrl+C**
- 如果 OpenCV 窗口卡死后台，关闭终端

### 如何关闭 OpenCV 窗口

- 原程序没有绑定退出键，不能按 q 退出
- 按 **Ctrl+C** 后，OpenCV 窗口可能仍存在
- 直接关闭 OpenCV 窗口即可

### 摄像头被占用

```powershell
# 查看哪个进程占用了摄像头（PowerShell）
Get-Process | Where-Object { $_.MainWindowTitle -like "*Camera*" }

# 或者在 VSCode 内置终端中，确保没有其他程序（Zoom、Teams、微信）使用摄像头
```

### VLC 找不到动态库

症状：`import vlc` 后调用时抛出 OSError 或 DLL 找不到。

```powershell
# 检查 VLC 是否在 PATH 中
where vlc

# 如果没有输出，手动添加（根据实际安装路径调整）：
$env:Path += ";C:\Program Files\VideoLAN\VLC"

# 或者在 PowerShell 中永久添加：
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";C:\Program Files\VideoLAN\VLC", "User")
```

### 程序成功运行的标志

1. 弹出一个 OpenCV 窗口，标题为路径字符串（如 `.../temp-images/image`）
2. 窗口显示摄像头画面
3. 如果检测到人脸，画黄色方框
4. 如果检测到眼睛，画绿色方框
5. 闭眼超过 1.5 秒时，听到 alarm.mp3 播放

---

## 推荐首次运行命令序列（一键复制）

```powershell
cd "d:\_718project\DBSE-monitor-master\DBSE-monitor-master"

# 如果没有虚拟环境：
python -m venv venv
.\venv\Scripts\Activate.ps1

# 安装依赖
pip install --upgrade pip
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.10" Pillow matplotlib python-vlc

# 验证依赖
python -c "import torch; print('torch', torch.__version__)"
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "import cv2; print('cv2', cv2.__version__)"
python -c "from torchvision import transforms; print('torchvision OK')"

# 检查环境
python tools/check_drowsiness_environment.py

# 检查模型
python tools/check_drowsiness_model.py

# 启动程序
cd Drowsiness
del temp-images\*.jpg
python notebook.py
```
