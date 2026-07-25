# ============================================================
# run_yolov3_image.py
# 文件用途：YOLOv3 单张图片推理测试
#          不打开摄像头，不连接 MQTT，仅 CPU 推理
#          输入一张图片，输出检测框和类别，保存结果图
#
# 用法：
#   python run_yolov3_image.py YoloV3/data/samples/dog.jpg
#   python run_yolov3_image.py path/to/your/image.jpg
#
# 未修改原始 YoloV3/ 下的任何文件
# ============================================================

import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from torch.autograd import Variable
from torchvision import transforms

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
YOLOV3_DIR = os.path.join(PROJECT_ROOT, "YoloV3")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# 将 YOLOv3 目录加入搜索路径
sys.path.insert(0, YOLOV3_DIR)

from models import Darknet
from utils import utils
from utils.datasets import ImageFolder


def pad_to_square(img, pad_value=0):
    """填充为正方形，保持宽高比"""
    import torch.nn.functional as F
    c, h, w = img.shape
    dim_diff = np.abs(h - w)
    pad1, pad2 = dim_diff // 2, dim_diff - dim_diff // 2
    if h <= w:
        pad = (0, 0, pad1, pad2)
    else:
        pad = (pad1, pad2, 0, 0)
    img = F.pad(img, pad, "constant", value=pad_value)
    return img, pad


def resize(image, size):
    """缩放到目标尺寸"""
    import torch.nn.functional as F
    return F.interpolate(image.unsqueeze(0), size=size, mode="nearest").squeeze(0)


def run(image_path):
    # ------------------------------------------------------------
    # 1. 检查输入文件
    # ------------------------------------------------------------
    if not os.path.isfile(image_path):
        print(f"[FAIL] 输入图片不存在: {image_path}")
        print(f"       工作目录: {os.getcwd()}")
        sys.exit(1)

    print(f"[输入]  {image_path}")

    # ------------------------------------------------------------
    # 2. 检查权重文件
    # ------------------------------------------------------------
    WEIGHTS_PATH = os.path.join(YOLOV3_DIR, "weights", "yolov3.weights")
    if not os.path.isfile(WEIGHTS_PATH):
        print(f"[FAIL] 权重文件不存在: {WEIGHTS_PATH}")
        print(f"       请手动下载: https://pjreddie.com/media/files/yolov3.weights")
        print(f"       放置到: YoloV3/weights/yolov3.weights")
        sys.exit(1)

    # ------------------------------------------------------------
    # 3. 加载模型（CPU）
    # ------------------------------------------------------------
    print(f"[模型]  加载配置...")
    CFG_PATH = os.path.join(YOLOV3_DIR, "config", "yolov3.cfg")
    model = Darknet(CFG_PATH, img_size=416)

    print(f"[模型]  加载权重...")
    model.load_darknet_weights(WEIGHTS_PATH)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[模型]  参数量: {total_params/1e6:.1f}M")

    # ------------------------------------------------------------
    # 4. 加载类别
    # ------------------------------------------------------------
    NAMES_PATH = os.path.join(YOLOV3_DIR, "data", "coco.names")
    classes = utils.load_classes(NAMES_PATH)
    print(f"[类别]  {len(classes)} 个类别")

    # ------------------------------------------------------------
    # 5. 图像预处理
    # ------------------------------------------------------------
    print(f"[预处理] 读取图像...")
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"[FAIL] 无法读取图像: {image_path}")
        sys.exit(1)

    orig_h, orig_w = original_img.shape[:2]
    print(f"[预处理] 原始尺寸: {orig_w}x{orig_h}")
    print(f"[预处理] 模型输入: 416x416")

    # BGR → RGB → Tensor → pad → resize
    rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_tensor = transforms.ToTensor()(Image.fromarray(rgb_img))
    img_tensor, pad = pad_to_square(img_tensor, 0)
    img_tensor = resize(img_tensor, 416)
    # 添加 batch 维度
    input_batch = img_tensor.unsqueeze(0)

    print(f"[预处理] 输入 shape: {tuple(input_batch.shape)}")

    # ------------------------------------------------------------
    # 6. 模型推理
    # ------------------------------------------------------------
    print(f"[推理]  前向传播...")
    Tensor = torch.FloatTensor  # CPU
    input_var = Variable(input_batch.type(Tensor))

    with torch.no_grad():
        detections = model(input_var)
        detections = utils.non_max_suppression(detections, conf_thres=0.5, nms_thres=0.4)

    # ------------------------------------------------------------
    # 7. 处理检测结果
    # ------------------------------------------------------------
    if detections[0] is None:
        print(f"[结果]  未检测到任何物体")
        return

    detection = detections[0]
    print(f"[结果]  检测到 {len(detection)} 个物体")
    print("-" * 60)

    # 映射坐标回原图尺寸
    detection = utils.rescale_boxes(detection, 416, (orig_h, orig_w))

    for i, (x1, y1, x2, y2, conf, cls_conf, cls_pred) in enumerate(detection):
        x1_i, y1_i = int(x1.item()), int(y1.item())
        x2_i, y2_i = int(x2.item()), int(y2.item())
        cls_name = classes[int(cls_pred.item())]
        cls_conf_val = cls_conf.item()

        print(f"  #{i+1:2d}  {cls_name:15s}  conf={cls_conf_val:.3f}  "
              f"box=({x1_i:4d},{y1_i:4d},{x2_i:4d},{y2_i:4d})")

        # 绘制检测框
        color_map = {
            "person": (255, 0, 255),
            "car": (0, 0, 255),
            "motorcycle": (0, 255, 255),
            "bus": (255, 0, 0),
            "dog": (255, 255, 0),
        }
        color = color_map.get(cls_name, (0, 255, 0))

        cv2.rectangle(original_img, (x1_i, y1_i), (x2_i, y2_i), color, 2)
        label = f"{cls_name} {cls_conf_val:.2f}"
        cv2.putText(original_img, label, (x1_i, y1_i - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # ------------------------------------------------------------
    # 8. 保存结果
    # ------------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "yolov3_test.jpg")
    cv2.imwrite(output_path, original_img)
    print(f"\n[输出]  {output_path}")
    print(f"[完成]")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python run_yolov3_image.py <图片路径>")
        print()
        print("示例:")
        print("  python run_yolov3_image.py YoloV3/data/samples/dog.jpg")
        print("  python run_yolov3_image.py YoloV3/data/samples/street.jpg")
        sys.exit(1)

    run(sys.argv[1])
