# ============================================================
# tools/check_drowsiness_environment.py
# 文件用途：Drowsiness 模块运行环境安全检查
#          只检查环境配置和资源文件，不启动摄像头持续推理
#          不修改任何文件，不安装依赖
#
# 运行方式：python tools/check_drowsiness_environment.py
#          （在项目根目录执行）
# ============================================================

import sys
import os
import platform

# ----------------------------------------------------------
# 路径常量
# ----------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DROWSINESS_DIR = os.path.join(PROJECT_ROOT, "Drowsiness")
MODEL_DIR = os.path.join(DROWSINESS_DIR, "Model")
HAAR_DIR = os.path.join(DROWSINESS_DIR, "haar_models")
TEMP_DIR = os.path.join(DROWSINESS_DIR, "temp-images")

RESULTS = []  # [(label, status, message)]


def report(label, status, message=""):
    """记录一条检查结果。status: PASS/WARN/FAIL"""
    RESULTS.append((label, status, message))
    if status == "PASS":
        print(f"  [PASS] {label}")
    elif status == "WARN":
        print(f"  [WARN] {label}")
    else:
        print(f"  [FAIL] {label}")
    if message:
        print(f"         {message}")


# ----------------------------------------------------------
# 1. Python 版本和操作系统
# ----------------------------------------------------------
print("=" * 60)
print("1. 系统和 Python 版本")
print("=" * 60)

py_ver = sys.version
major, minor = sys.version_info[:2]
print(f"  Python 版本: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
print(f"  操作系统: {platform.system()} {platform.release()}")

if (major, minor) < (3, 7):
    report("Python 版本", "FAIL", "需要 Python >= 3.7，当前版本过低")
elif (major, minor) > (3, 11):
    report("Python 版本", "WARN", "Python >= 3.12 可能与旧版 PyTorch 不兼容，建议 3.7~3.10")
else:
    report("Python 版本", "PASS")

if platform.system() != "Windows":
    report("操作系统", "WARN", "当前不在 Windows，部分行为可能不同")
else:
    report("操作系统", "PASS")


# ----------------------------------------------------------
# 2. cv2 (OpenCV)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("2. OpenCV (cv2)")
print("=" * 60)

try:
    import cv2
    cv2_ver = cv2.__version__
    print(f"  OpenCV 版本: {cv2_ver}")
    report("import cv2", "PASS")
except ImportError as e:
    report("import cv2", "FAIL", f"无法导入 cv2: {e}\n"
            "  修复: pip install opencv-python")
    cv2 = None


# ----------------------------------------------------------
# 3. torch
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3. PyTorch (torch)")
print("=" * 60)

torch_ok = False
try:
    import torch
    torch_ver = torch.__version__
    print(f"  PyTorch 版本: {torch_ver}")
    torch_ok = True
    report("import torch", "PASS")
except ImportError as e:
    report("import torch", "FAIL", f"无法导入 torch: {e}\n"
            "  修复: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")

if torch_ok:
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA 可用: {cuda_available}")
    if cuda_available:
        report("CUDA", "PASS", f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        report("CUDA", "WARN", "仅 CPU 可用，推理速度可能较慢。Windows CPU 训练环境无需 CUDA。")


# ----------------------------------------------------------
# 4. torchvision
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("4. torchvision")
print("=" * 60)

try:
    import torchvision
    tv_ver = torchvision.__version__
    print(f"  torchvision 版本: {tv_ver}")
    report("import torchvision", "PASS")
except ImportError as e:
    report("import torchvision", "FAIL", f"无法导入 torchvision: {e}\n"
            "  修复: pip install torchvision --index-url https://download.pytorch.org/whl/cpu")


# ----------------------------------------------------------
# 5. PIL (Pillow)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("5. Pillow (PIL)")
print("=" * 60)

try:
    from PIL import Image
    import PIL
    print(f"  Pillow 版本: {PIL.__version__}")
    report("import PIL", "PASS")
except ImportError as e:
    report("import PIL", "FAIL", f"无法导入 Pillow: {e}\n"
            "  修复: pip install Pillow")


# ----------------------------------------------------------
# 6. matplotlib
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("6. matplotlib")
print("=" * 60)

try:
    import matplotlib
    print(f"  matplotlib 版本: {matplotlib.__version__}")
    report("import matplotlib", "PASS")
except ImportError as e:
    report("import matplotlib", "WARN", f"无法导入 matplotlib: {e}\n"
            "  notebook.py 中有 import 但核心功能不依赖绘图。\n"
            "  修复: pip install matplotlib")


# ----------------------------------------------------------
# 7. python-vlc + VLC 系统库
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("7. VLC (python-vlc + 系统 VLC)")
print("=" * 60)

vlc_ok = False
try:
    import vlc
    print(f"  python-vlc 导入成功")
    report("import vlc", "PASS")
    vlc_ok = True
except ImportError as e:
    report("import vlc", "FAIL", f"无法导入 python-vlc: {e}\n"
            "  修复: pip install python-vlc")

if vlc_ok:
    try:
        instance = vlc.Instance()
        version_str = vlc.libvlc_get_version().decode() if hasattr(vlc, 'libvlc_get_version') else "unknown"
        print(f"  VLC 动态库版本: {version_str}")
        report("VLC 动态库", "PASS")
    except Exception as e:
        report("VLC 动态库", "FAIL", f"无法加载 VLC 动态库: {e}\n"
                "  Windows: 安装 VLC Media Player (https://www.videolan.org/)\n"
                "  安装后需重启终端使其加入 PATH。\n"
                "  如果仍失败，尝试将 VLC 安装目录加入 PATH 环境变量。")


# ----------------------------------------------------------
# 8. 摄像头检查
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("8. 摄像头")
print("=" * 60)

if cv2 is not None:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print(f"  摄像头 0 打开成功")
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"  读取帧成功: {w}x{h}")
            report("摄像头", "PASS", f"分辨率 {w}x{h}")
        else:
            report("摄像头", "WARN", "摄像头打开但读取帧失败。\n"
                    "  可能被其他应用占用，或摄像头需要预热。")
    else:
        report("摄像头", "FAIL", "无法打开摄像头 0。\n"
                "  检查: 是否有其他程序占用摄像头？\n"
                "        笔记本是否关闭了摄像头物理开关？\n"
                "        尝试更改摄像头编号（0→1）。")
    cap.release()
    print(f"  摄像头已释放")
else:
    report("摄像头", "FAIL", "OpenCV 未安装，无法检查摄像头")


# ----------------------------------------------------------
# 9. 模型文件
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("9. 模型文件")
print("=" * 60)

model_files = [
    ("BlinkModel.t7", os.path.join(MODEL_DIR, "BlinkModel.t7"), "主眨眼检测模型"),
    ("model_4_64.t7", os.path.join(MODEL_DIR, "model_4_64.t7"), "备选模型"),
    ("model_10_64.t7", os.path.join(MODEL_DIR, "model_10_64.t7"), "备选模型"),
]

for name, path, desc in model_files:
    if os.path.isfile(path):
        size_kb = os.path.getsize(path) / 1024
        print(f"  {name} ({size_kb:.1f} KB)  — {desc}")
        report(f"模型: {name}", "PASS")
    else:
        report(f"模型: {name}", "FAIL", f"缺少: {path}\n  用途: {desc}")


# ----------------------------------------------------------
# 10. Haar Cascade 文件
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("10. Haar Cascade 文件")
print("=" * 60)

haar_files = [
    ("haarcascade_frontalface_default.xml", os.path.join(HAAR_DIR, "haarcascade_frontalface_default.xml"), "人脸检测"),
    ("haarcascade_eye.xml", os.path.join(HAAR_DIR, "haarcascade_eye.xml"), "眼睛检测"),
]

for name, path, desc in haar_files:
    if os.path.isfile(path):
        size_kb = os.path.getsize(path) / 1024
        print(f"  {name} ({size_kb:.1f} KB)  — {desc}")
        report(f"Haar: {name}", "PASS")
    else:
        report(f"Haar: {name}", "FAIL", f"缺少: {path}\n  用途: {desc}")


# ----------------------------------------------------------
# 11. alarm.mp3
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("11. 报警音频")
print("=" * 60)

alarm_path = os.path.join(DROWSINESS_DIR, "alarm.mp3")
if os.path.isfile(alarm_path):
    size_kb = os.path.getsize(alarm_path) / 1024
    print(f"  alarm.mp3 ({size_kb:.1f} KB)")
    report("alarm.mp3", "PASS")
else:
    report("alarm.mp3", "FAIL", f"缺少: {alarm_path}\n  没有报警音频，程序可运行但报警无声")


# ----------------------------------------------------------
# 12. temp-images 目录可写性
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("12. temp-images 目录")
print("=" * 60)

if os.path.isdir(TEMP_DIR):
    test_file = os.path.join(TEMP_DIR, "_check_write.tmp")
    try:
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
        print(f"  temp-images/ 可写")
        report("temp-images/", "PASS")
    except Exception as e:
        report("temp-images/", "FAIL", f"目录存在但不可写入: {e}")
else:
    report("temp-images/", "FAIL", f"目录不存在: {TEMP_DIR}\n"
            "  该目录用于存放摄像头帧和检测结果图，程序运行前需存在。")


# ----------------------------------------------------------
# 汇总
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("检查结果汇总")
print("=" * 60)

pass_count = sum(1 for _, s, _ in RESULTS if s == "PASS")
warn_count = sum(1 for _, s, _ in RESULTS if s == "WARN")
fail_count = sum(1 for _, s, _ in RESULTS if s == "FAIL")

print(f"  PASS: {pass_count}   WARN: {warn_count}   FAIL: {fail_count}")
print()

if fail_count == 0:
    print(">> 所有检查通过。可以尝试运行 Drowsiness 模块。")
else:
    print(">> 存在失败项。请先修复上述 [FAIL] 项后再运行。")
    print(">> 参考: docs/06_run_drowsiness_in_vscode.md")
