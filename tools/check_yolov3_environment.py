# ============================================================
# tools/check_yolov3_environment.py
# 文件用途：检查 YOLOv3 模块运行所需的资源和依赖
#          不启动摄像头，不加载大模型
# 运行方式：python tools/check_yolov3_environment.py（在项目根目录）
# ============================================================

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLOV3_DIR = os.path.join(PROJECT_ROOT, "YoloV3")

RESULTS = []


def report(label, status, message=""):
    RESULTS.append((label, status, message))
    prefix = {"PASS": "  [PASS]", "WARN": "  [WARN]", "FAIL": "  [FAIL]"}
    print(f"{prefix.get(status, '  [?]')} {label}")
    if message:
        print(f"         {message}")


# ----------------------------------------------------------
# 1. Python 依赖
# ----------------------------------------------------------
print("=" * 60)
print("1. Python 依赖")
print("=" * 60)

# torch
try:
    import torch
    print(f"  torch {torch.__version__}")
    report("import torch", "PASS")
except ImportError as e:
    report("import torch", "FAIL", str(e))

# torchvision
try:
    import torchvision
    print(f"  torchvision {torchvision.__version__}")
    report("import torchvision", "PASS")
except ImportError as e:
    report("import torchvision", "FAIL", str(e))

# numpy
try:
    import numpy
    print(f"  numpy {numpy.__version__}")
    report("import numpy", "PASS")
except ImportError as e:
    report("import numpy", "FAIL", str(e))

# cv2
try:
    import cv2
    print(f"  cv2 {cv2.__version__}")
    report("import cv2", "PASS")
except ImportError as e:
    report("import cv2", "FAIL", str(e))

# PIL
try:
    from PIL import Image
    import PIL
    print(f"  Pillow {PIL.__version__}")
    report("import PIL", "PASS")
except ImportError as e:
    report("import PIL", "FAIL", str(e))

# matplotlib (notebook.py 有 import，但单图推理不一定需要)
try:
    import matplotlib
    print(f"  matplotlib {matplotlib.__version__}")
    report("import matplotlib", "PASS")
except ImportError as e:
    report("import matplotlib", "WARN", f"notebook.py 有 import 但单图推理不一定需要: {e}")

# tqdm (utils/utils.py 文件顶部 import，模块加载即需要)
try:
    import tqdm
    print(f"  tqdm installed")
    report("import tqdm", "PASS")
except ImportError:
    report("import tqdm", "FAIL", "utils/utils.py 在模块加载时需要 tqdm，\n"
           "         修复: pip install tqdm")


# ----------------------------------------------------------
# 2. 本地模块导入
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("2. YOLOv3 本地模块")
print("=" * 60)

sys.path.insert(0, YOLOV3_DIR)

try:
    from models import Darknet
    print(f"  models.Darknet 导入成功")
    report("from models import Darknet", "PASS")
except Exception as e:
    report("from models import Darknet", "FAIL", str(e))

try:
    from utils import utils as yolo_utils
    print(f"  utils.utils 导入成功")
    report("from utils import utils", "PASS")
except Exception as e:
    report("from utils import utils", "FAIL", str(e))

try:
    from utils.datasets import ImageFolder
    print(f"  utils.datasets.ImageFolder 导入成功")
    report("from utils.datasets import ImageFolder", "PASS")
except Exception as e:
    report("from utils.datasets import ImageFolder", "FAIL", str(e))

try:
    from utils.parse_config import parse_model_config
    print(f"  utils.parse_config 导入成功")
    report("from utils.parse_config import parse_model_config", "PASS")
except Exception as e:
    report("from utils.parse_config import parse_model_config", "FAIL", str(e))


# ----------------------------------------------------------
# 3. 配置文件
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3. 配置文件")
print("=" * 60)

cfg_path = os.path.join(YOLOV3_DIR, "config", "yolov3.cfg")
if os.path.isfile(cfg_path):
    size_kb = os.path.getsize(cfg_path) / 1024
    report("config/yolov3.cfg", "PASS", f"{size_kb:.1f} KB")
else:
    report("config/yolov3.cfg", "FAIL", "模型结构配置文件缺失")


# ----------------------------------------------------------
# 4. 类别文件
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("4. 类别文件")
print("=" * 60)

names_path = os.path.join(YOLOV3_DIR, "data", "coco.names")
if os.path.isfile(names_path):
    with open(names_path, "r") as f:
        names = f.read().strip().split("\n")
    report("data/coco.names", "PASS", f"{len(names)} 个类别")
else:
    report("data/coco.names", "FAIL", "COCO 类别文件缺失")


# ----------------------------------------------------------
# 5. 权重文件（关键）
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("5. 权重文件")
print("=" * 60)

weights_path = os.path.join(YOLOV3_DIR, "weights", "yolov3.weights")
if os.path.isfile(weights_path):
    size_mb = os.path.getsize(weights_path) / (1024 * 1024)
    report("weights/yolov3.weights", "PASS", f"{size_mb:.1f} MB")
else:
    report("weights/yolov3.weights", "FAIL",
           "模型权重不存在！\n"
           "         下载: https://pjreddie.com/media/files/yolov3.weights\n"
           "         放置: YoloV3/weights/yolov3.weights")


# ----------------------------------------------------------
# 6. 测试图片
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("6. 测试图片")
print("=" * 60)

samples_dir = os.path.join(YOLOV3_DIR, "data", "samples")
if os.path.isdir(samples_dir):
    images = [f for f in os.listdir(samples_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    report("data/samples/", "PASS", f"{len(images)} 张测试图片")
    for img in sorted(images)[:5]:
        print(f"         {img}")
    if len(images) > 5:
        print(f"         ... 还有 {len(images) - 5} 张")
else:
    report("data/samples/", "FAIL", "测试图片目录不存在")


# ----------------------------------------------------------
# 7. output 目录检查
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("7. output 目录")
print("=" * 60)

output_dir = os.path.join(PROJECT_ROOT, "outputs")
if os.path.isdir(output_dir):
    report("outputs/", "PASS", "已存在，可写入")
else:
    report("outputs/", "WARN", "不存在，运行 run_yolov3_image.py 时自动创建")


# ----------------------------------------------------------
# 汇总
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("汇总")
print("=" * 60)

pass_count = sum(1 for _, s, _ in RESULTS if s == "PASS")
warn_count = sum(1 for _, s, _ in RESULTS if s == "WARN")
fail_count = sum(1 for _, s, _ in RESULTS if s == "FAIL")

print(f"  PASS: {pass_count}   WARN: {warn_count}   FAIL: {fail_count}")

if fail_count > 0:
    print("\n  >> 存在 [FAIL] 项，请先修复。")
    print("  >> 最常见问题：缺少 yolov3.weights（需手动下载 237MB）")
else:
    print("\n  >> 所有检查通过。")
