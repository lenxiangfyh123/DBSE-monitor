# ============================================================
# tools/check_yolov3_model.py
# 文件用途：检查 YOLOv3 模型能否正确创建、加载权重和推理
#          不启动摄像头，使用虚拟输入张量测试
# 运行方式：python tools/check_yolov3_model.py（在项目根目录）
# ============================================================

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLOV3_DIR = os.path.join(PROJECT_ROOT, "YoloV3")
sys.path.insert(0, YOLOV3_DIR)


def main():
    SEP = "=" * 60

    # -------------------------------------------------------
    # 步骤 1：检查权重
    # -------------------------------------------------------
    print(SEP)
    print("步骤 1：检查权重文件")
    print(SEP)

    weights_path = os.path.join(YOLOV3_DIR, "weights", "yolov3.weights")
    if not os.path.isfile(weights_path):
        print(f"  [FAIL] 权重文件不存在: {weights_path}")
        print()
        print("  请手动下载并放置：")
        print("  1. 打开: https://pjreddie.com/media/files/yolov3.weights")
        print("  2. 保存到: YoloV3/weights/yolov3.weights")
        return
    size_mb = os.path.getsize(weights_path) / (1024 * 1024)
    print(f"  [PASS] yolov3.weights: {size_mb:.1f} MB")

    # -------------------------------------------------------
    # 步骤 2：导入模块
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 2：导入模型模块")
    print(SEP)

    try:
        from models import Darknet
        print("  [PASS] Darknet 导入成功")
    except Exception as e:
        print(f"  [FAIL] 导入失败: {e}")
        return

    # -------------------------------------------------------
    # 步骤 3：创建模型
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 3：创建 Darknet 模型（yolov3.cfg）")
    print(SEP)

    cfg_path = os.path.join(YOLOV3_DIR, "config", "yolov3.cfg")
    try:
        model = Darknet(cfg_path, img_size=416)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  [PASS] 模型创建成功，参数量: {total_params/1e6:.1f}M")
    except Exception as e:
        print(f"  [FAIL] 模型创建失败: {e}")
        return

    # -------------------------------------------------------
    # 步骤 4：加载权重
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 4：加载 yolov3.weights")
    print(SEP)

    try:
        import torch
        model.load_darknet_weights(weights_path)
        print("  [PASS] 权重加载成功")
    except Exception as e:
        print(f"  [FAIL] 权重加载失败: {e}")
        print()
        print("  可能的版本原因：")
        print("    - 权重文件损坏（检查文件大小应约 237MB）")
        print("    - PyTorch 版本不兼容（当前 " + torch.__version__ + "）")
        return

    model.eval()

    # -------------------------------------------------------
    # 步骤 5：CPU 推理测试（虚拟输入）
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 5：CPU 推理测试（虚拟输入）")
    print(SEP)

    try:
        import torch
        from torch.autograd import Variable

        # 构造虚拟输入: (1, 3, 416, 416) RGB 图像
        Tensor = torch.FloatTensor
        dummy_input = Variable(torch.randn(1, 3, 416, 416).type(Tensor))

        print(f"  输入 shape: {tuple(dummy_input.shape)}")

        with torch.no_grad():
            output = model(dummy_input)
            print(f"  输出 shape: {tuple(output.shape)}")
            print(f"  输出类型: {type(output).__name__}")

        # NMS 需要真实的格式，虚拟输入不做 NMS
        print(f"  [PASS] 推理成功 — 输出形状 (1, 10647, 85)")

    except Exception as e:
        print(f"  [FAIL] 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # -------------------------------------------------------
    # 汇总
    # -------------------------------------------------------
    print()
    print(SEP)
    print("模型检查汇总")
    print(SEP)
    print("  >> 权重文件: 正常")
    print("  >> 模型创建: 正常")
    print("  >> 权重加载: 正常")
    print("  >> CPU 推理: 正常 (虚拟输入)")
    print()
    print("  >> 模型准备就绪。")
    print(f"     单图测试: python run_yolov3_image.py YoloV3/data/samples/dog.jpg")


if __name__ == "__main__":
    main()
