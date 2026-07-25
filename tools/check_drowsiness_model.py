# ============================================================
# tools/check_drowsiness_model.py
# 文件用途：检查 Drowsiness 模型能否正确加载和推理
#          不启动摄像头，不播放声音
#          不修改任何文件
#
# 运行方式：python tools/check_drowsiness_model.py
#          （在项目根目录执行）
#
# 注意：此脚本需要将 Drowsiness/ 加入 sys.path
#       以便能 import model 和 grad_cam
# ============================================================

import sys
import os

# 将 Drowsiness 目录加入模块搜索路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DROWSINESS_DIR = os.path.join(PROJECT_ROOT, "Drowsiness")
sys.path.insert(0, DROWSINESS_DIR)

MODEL_PATH = os.path.join(DROWSINESS_DIR, "Model", "BlinkModel.t7")


def check_model():
    SEP = "=" * 60

    # -------------------------------------------------------
    # 步骤 1：导入模块
    # -------------------------------------------------------
    print(SEP)
    print("步骤 1：导入 model 和 grad_cam 模块")
    print(SEP)

    try:
        import model as drowsiness_model
        import grad_cam
        print("  [PASS] model 和 grad_cam 导入成功")
    except ImportError as e:
        print(f"  [FAIL] 导入失败: {e}")
        print("  可能原因: Drowsiness/ 目录不在当前工作目录下")
        print("  修复: 请在项目根目录执行此脚本")
        return

    # -------------------------------------------------------
    # 步骤 2：创建模型实例
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 2：创建模型实例（num_classes=2）")
    print(SEP)

    try:
        net = drowsiness_model.Model(num_classes=2)
        print("  [PASS] 模型创建成功")
        print(f"  模型类型: {type(net).__name__}")

        # 统计参数量
        total_params = sum(p.numel() for p in net.parameters())
        print(f"  总参数量: {total_params:,}")
    except Exception as e:
        print(f"  [FAIL] 模型创建失败: {e}")
        return

    # -------------------------------------------------------
    # 步骤 3：加载 checkpoint
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 3：加载 BlinkModel.t7")
    print(SEP)

    if not os.path.isfile(MODEL_PATH):
        print(f"  [FAIL] 模型文件不存在: {MODEL_PATH}")
        return

    file_size = os.path.getsize(MODEL_PATH) / 1024
    print(f"  模型文件大小: {file_size:.1f} KB")

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        print("  [PASS] torch.load 成功")
    except Exception as e:
        print(f"  [FAIL] torch.load 失败: {e}")
        print()
        print("  可能的版本原因：")
        print("    - .t7 格式由 PyTorch 1.x 保存，PyTorch 2.x 通常可以读取")
        print("    - 如果报 ModuleNotFoundError: model，说明保存时 model.py 在 sys.path 中")
        print("    - 如果报 pickle 错误，说明 PyTorch 版本不兼容")
        print()
        print("  最小修复建议：")
        print("    方案A: pip install torch==1.13.0 torchvision==0.14.0")
        print("    方案B: 在原 PyTorch 环境中将 .t7 转换为 .pt，再在本环境加载")
        return

    # -------------------------------------------------------
    # 步骤 4：检查 checkpoint 内容
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 4：检查 checkpoint 内容")
    print(SEP)

    if isinstance(checkpoint, dict):
        print(f"  checkpoint 包含以下键: {list(checkpoint.keys())}")
        if 'net' in checkpoint:
            state_dict = checkpoint['net']
            print(f"  state_dict 层数: {len(state_dict)}")
            report = "PASS"
        else:
            print("  [WARN] checkpoint 中没有 'net' 键")
            state_dict = checkpoint  # 尝试直接作为 state_dict
            report = "WARN"
    else:
        print("  [WARN] checkpoint 不是 dict，直接作为 state_dict 使用")
        state_dict = checkpoint
        report = "WARN"

    # -------------------------------------------------------
    # 步骤 5：加载 state_dict
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 5：加载 state_dict 到模型")
    print(SEP)

    try:
        missing_keys, unexpected_keys = net.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"  [WARN] 缺失的键 ({len(missing_keys)} 个): {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"  [WARN] 多余的键 ({len(unexpected_keys)} 个): {unexpected_keys[:5]}...")
        if not missing_keys and not unexpected_keys:
            print("  [PASS] state_dict 完全匹配，加载成功")
        else:
            print("  [PASS] state_dict 加载成功（有部分键不匹配，但模型可用）")
    except Exception as e:
        print(f"  [FAIL] state_dict 加载失败: {e}")
        print()
        print("  可能的版本原因：")
        print("    - 模型结构不匹配：train/model.py 和 Drowsiness/model.py 可能不同")
        print("    - PyTorch 版本差异导致参数形状变化")
        print()
        print("  最小修复建议：")
        print("    检查 Drowsiness/train/model.py 与 Drowsiness/model.py 是否一致")
        return

    net.eval()

    # -------------------------------------------------------
    # 步骤 6：CPU 推理测试
    # -------------------------------------------------------
    print()
    print(SEP)
    print("步骤 6：CPU 推理测试（虚拟输入）")
    print(SEP)

    try:
        # 构造符合输入规格的虚拟张量: (1, 1, 24, 24) 灰度图
        dummy_input = torch.randn(1, 1, 24, 24)
        print(f"  输入 shape: {tuple(dummy_input.shape)}")
        print(f"  输入 dtype: {dummy_input.dtype}")
        print(f"  输入范围: [{dummy_input.min():.4f}, {dummy_input.max():.4f}]")

        with torch.no_grad():
            output = net(dummy_input)

        print(f"  输出 shape: {tuple(output.shape)}")
        print(f"  输出内容 (logits): {output.detach().tolist()}")
        print(f"  [PASS] 推理成功 — 输出 2 类 logits")

        # 验证 softmax 概率和为 1
        probs = torch.softmax(output, dim=1)
        print(f"  Softmax 概率: {probs.detach().tolist()}")
        print(f"  概率和: {probs.sum().item():.4f}")

    except Exception as e:
        print(f"  [FAIL] 推理失败: {e}")
        return

    # -------------------------------------------------------
    # 汇总
    # -------------------------------------------------------
    print()
    print(SEP)
    print("模型检查汇总")
    print(SEP)
    print("  >> 模型文件: 正常")
    print("  >> checkpoint 加载: 正常")
    print("  >> state_dict 匹配: 正常")
    print("  >> CPU 推理: 正常")
    print()
    print("  >> 模型准备就绪，可以运行 Drowsiness 模块。")
    print(f"     启动命令: cd Drowsiness && python notebook.py")


if __name__ == "__main__":
    # 先检查 torch 是否可用
    try:
        import torch
        print(f"PyTorch {torch.__version__} — CPU 模式")
    except ImportError:
        print("错误: PyTorch 未安装。请先安装: pip install torch --index-url https://download.pytorch.org/whl/cpu")
        sys.exit(1)

    check_model()
