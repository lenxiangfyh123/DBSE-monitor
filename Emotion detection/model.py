# ============================================================
# 文件：Emotion detection/model.py
# 文件用途：定义情绪识别 CNN 模型架构
# 注意：此文件内容与 Drowsiness/model.py 完全相同
#       两个模块共享同一套模型架构（SeparableConv2d + ResidualBlock）
#       唯一的区别是实例化时的 num_classes 参数：
#         - 眨眼检测：num_classes=2（Close/Open）
#         - 情绪识别：num_classes=7（7 种情绪）
#
# 上游输入：由 notebook.py 的 detect_emotion() 函数实例化
# 下游输出：模型实例（nn.Module），输出 7 类 logits
#
# 主要依赖：torch.nn
#
# 运行入口：本文件不直接运行，被 notebook.py 和 train/train.py 导入
# 适用环境：普通电脑和 Jetson 通用（纯 PyTorch，无硬件依赖）
#
# 阅读前提：应先阅读 Drowsiness/model.py（内容完全一致）
# ============================================================

import torch.nn as nn

# ============================================================
# 类：SeparableConv2d — 深度可分离卷积
# 作用：替代普通卷积，先逐通道卷积再 1×1 融合，大幅减少参数
# 输入形状：(N, C_in, H, W)
# 输出形状：(N, C_out, H', W')
# ============================================================
class SeparableConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        # depthwise：每个通道独立做空间卷积
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels,
                                   bias=bias)
        # pointwise：1×1 卷积融合通道信息
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# ============================================================
# 类：ResidualBlock — 残差块（带下采样）
# 两条分支：主路径（SepConv→BN→ReLU→SepConv→BN→MaxPool）
#          跳跃连接（1×1 Conv→BN，stride=2 匹配尺寸）
# 输入：(N, in_channeld, H, W)
# 输出：(N, out_channels, H/2, W/2)
# ============================================================
class ResidualBlock(nn.Module):

    def __init__(self, in_channeld, out_channels):
        super(ResidualBlock, self).__init__()

        self.residual_conv = nn.Conv2d(in_channels=in_channeld, out_channels=out_channels, kernel_size=1, stride=2,
                                       bias=False)
        self.residual_bn = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)

        self.sepConv1 = SeparableConv2d(in_channels=in_channeld, out_channels=out_channels, kernel_size=3, bias=False,
                                        padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)
        self.relu = nn.ReLU()

        self.sepConv2 = SeparableConv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, bias=False,
                                        padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=0.99, eps=1e-3)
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
# 类：Model — 情绪识别主模型
# 输入形状：(N, 1, 48, 48)  单通道灰度人脸图
# 输出形状：(N, 7)  — 7 种情绪的 logits
#       类别：Angry, Disgust, Fear, Happy, Sad, Surprised, Neutral
#
# 网络结构与 Drowsiness/model.py 相同，仅输入尺寸不同：
#   48×48 → 24×24 → 12×12 → 6×6 → 3×3 → 1×1（4 次下采样）
# 总参数量约 5 万
# ============================================================
class Model(nn.Module):

    def __init__(self, num_classes):
        """
        参数：
            num_classes: int — 分类数，情绪检测为 7
        """
        super(Model, self).__init__()

        # 初始卷积：1 通道灰度 → 8 通道
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8, affine=True, momentum=0.99, eps=1e-3)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(8, momentum=0.99, eps=1e-3)
        self.relu2 = nn.ReLU()

        # 4 个残差块：逐步增加通道、减小空间尺寸
        self.module1 = ResidualBlock(in_channeld=8, out_channels=16)
        self.module2 = ResidualBlock(in_channeld=16, out_channels=32)
        self.module3 = ResidualBlock(in_channeld=32, out_channels=64)
        self.module4 = ResidualBlock(in_channeld=64, out_channels=128)

        # 分类头
        self.last_conv = nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=3, padding=1)
        self.avgp = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, input):
        """
        参数：
            input: Tensor (N, 1, 48, 48) — 灰度人脸图像批次
        返回：
            Tensor (N, num_classes) — 类别 logits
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
