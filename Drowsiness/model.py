# ============================================================
# 文件：Drowsiness/model.py
# 文件用途：定义眨眼检测的轻量级 CNN 模型架构
#
# 上游输入：由 notebook.py 的 drow() 函数实例化使用
# 下游输出：模型实例（nn.Module），输出 2 类 logits（Close/Open）
#
# 主要依赖：torch.nn
#
# 运行入口：本文件不直接运行，被 notebook.py 和 train/train.py 导入
# 适用环境：普通电脑和 Jetson 通用（纯 PyTorch，无硬件依赖）
#
# 阅读前提：应对 CNN（卷积 → BN → ReLU → 池化）有基本理解
#          应先了解 ResidualBlock 和 SeparableConv2d 的概念
# ============================================================

import torch.nn as nn

# ============================================================
# 类：SeparableConv2d — 深度可分离卷积
# 作用：替代普通卷积，减少参数量和计算量
#       分为 depthwise（逐通道卷积）+ pointwise（1×1 通道融合）
# 输入形状：(N, C_in, H, W)
# 输出形状：(N, C_out, H', W')
# 注意：本项目所有模型的卷积层均使用此结构，适合边缘设备
# ============================================================
class SeparableConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        # 【预处理】depthwise：每个输入通道独立卷积，groups=in_channels 实现
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels,
                                   bias=bias)
        # pointwise：1×1 卷积融合所有通道
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# ============================================================
# 类：ResidualBlock — 残差块
# 作用：每个残差块包含两条路径
#       主路径：SepConv1 → BN → ReLU → SepConv2 → BN → MaxPool
#       跳跃连接：1×1 Conv → BN（用于匹配通道数和空间尺寸）
#       最终输出 = 主路径 + 跳跃连接
# 输入形状：(N, in_channels, H, W)
# 输出形状：(N, out_channels, H/2, W/2)  — stride=2 的 MaxPool 会下采样
# 参数：in_channeld（注意原代码拼写为 in_channeld，不是 in_channels）
# ============================================================
class ResidualBlock(nn.Module):

    def __init__(self, in_channeld, out_channels):
        super(ResidualBlock, self).__init__()

        # 跳跃连接分支：1×1 卷积 + BN，步长 2 匹配主路径下采样
        self.residual_conv = nn.Conv2d(in_channels=in_channeld, out_channels=out_channels, kernel_size=1, stride=2,
                                       bias=False)
        self.residual_bn = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)

        # 主路径第 1 步：深度可分离卷积
        self.sepConv1 = SeparableConv2d(in_channels=in_channeld, out_channels=out_channels, kernel_size=3, bias=False,
                                        padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)
        self.relu = nn.ReLU()

        # 主路径第 2 步：深度可分离卷积
        self.sepConv2 = SeparableConv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, bias=False,
                                        padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)
        # MaxPool 完成 2 倍下采样
        self.maxp = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        res = self.residual_conv(x)
        res = self.residual_bn(res)
        x = self.sepConv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.sepConv2(x)
        x = self.bn2(x)
        x = self.maxp(x)
        return res + x


# ============================================================
# 类：Model — 眨眼检测主模型
# 输入形状：(N, 1, 24, 24)  单通道灰度图
# 输出形状：(N, num_classes)  默认为 (N, 2)：Close/Open 的 logits
#
# 网络结构（自顶向下）：
#   Conv1(1→8, 3×3) → BN → ReLU
#   Conv2(8→8, 3×3) → BN → ReLU
#   ResidualBlock(8→16)    → 特征图 8×8×16
#   ResidualBlock(16→32)   → 特征图 4×4×32
#   ResidualBlock(32→64)   → 特征图 2×2×64
#   ResidualBlock(64→128)  → 特征图 1×1×128
#   Conv(128→num_classes)  → AdaptiveAvgPool2d → Flatten
#
# 设计特点：
#   - 使用 SeparableConv2d 大幅减少参数
#   - 4 个残差块逐步下采样（24→12→6→3→1）
#   - 最终全局平均池化替代全连接层
#   - 总参数量约 5 万，适合 Jetson 等边缘设备
# ============================================================
class Model(nn.Module):

    def __init__(self, num_classes):
        """
        参数：
            num_classes: int — 分类数，眨眼检测为 2（Close/Open）
        无副作用，仅构建网络层
        """
        super(Model, self).__init__()

        # 【预处理】初始卷积层：输入 1 通道灰度 → 8 通道
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8, affine=True, momentum=0.99, eps=1e-3)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(8, momentum=0.99, eps=1e-3)
        self.relu2 = nn.ReLU()

        # 4 个残差块逐步加深通道并下采样
        # 每次下采样：空间尺寸减半，通道数翻倍
        self.module1 = ResidualBlock(in_channeld=8, out_channels=16)
        self.module2 = ResidualBlock(in_channeld=16, out_channels=32)
        self.module3 = ResidualBlock(in_channeld=32, out_channels=64)
        self.module4 = ResidualBlock(in_channeld=64, out_channels=128)

        # 【模型推理】分类头：1×1 Conv → 全局平均池化 → 展平
        self.last_conv = nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=3, padding=1)
        self.avgp = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, input):
        """
        参数：
            input: Tensor, shape (N, 1, 24, 24) — 灰度眼部图像批次
        返回：
            Tensor, shape (N, num_classes) — 类别 logits（未经过 softmax）
        """
        x = input
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.module1(x)
        x = self.module2(x)
        x = self.module3(x)
        x = self.module4(x)
        x = self.last_conv(x)
        x = self.avgp(x)
        x = x.view((x.shape[0], -1))
        return x
