# =============================================================================
# 文件名称: models.py
# 文件用途: YOLOv3 目标检测网络的核心模型定义文件。
#           包含 Darknet 主干网络类、YOLOLayer 检测层类、模块构建函数 create_modules，
#           以及权重的加载/保存函数。
#
# 上下游关系:
#   - 上游（谁调用本文件）:
#       - detect.py: 推理时直接实例化 Darknet 并调用 forward 进行目标检测
#       - train.py: 训练时实例化 Darknet，传入 targets 计算损失并反向传播
#       - test.py: 评估模型性能时加载模型进行推理
#   - 下游（本文件依赖谁）:
#       - utils.parse_config: 解析 .cfg 配置文件的 parse_model_config / parse_data_config
#       - utils.utils: build_targets（构建训练目标）、to_cpu、non_max_suppression
#       - PyTorch (torch, torch.nn, torch.nn.functional)
#       - NumPy
#
# 主要依赖:
#   - torch >= 1.0
#   - numpy
#   - matplotlib (仅用于可视化，非核心依赖)
#
# 如何运行:
#   - 笔记本电脑 (Laptop / CPU):
#       直接 python detect.py --model_def config/yolov3.cfg --weights_path weights/yolov3.weights
#       训练时需要 GPU，CPU 训练极慢不推荐
#   - Jetson (如 Jetson Nano/TX2/Xavier):
#       python detect.py --model_def config/yolov3.cfg --weights_path weights/yolov3.weights --conf_thres 0.3
#       建议使用 TensorRT 加速或降低输入分辨率 (--img_size 320) 以提高帧率
#
# 阅读前提（建议按顺序阅读）:
#   1. 了解 YOLOv3 论文核心思想：多尺度检测、anchor boxes、Darknet-53 骨干网络
#   2. 熟悉 PyTorch 的 nn.Module、nn.ModuleList、nn.Sequential 的基本用法
#   3. 了解 YOLO 的输出格式：(batch, num_anchors, grid, grid, 5 + num_classes)
#      其中 5 = (tx, ty, tw, th, objectness)
#   4. 理解 .cfg 配置文件的结构：[net] 超参数段 + 各层 [convolutional]/[yolo]/[route]/[shortcut]/[upsample]/[maxpool]
# =============================================================================

from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np

from utils.parse_config import *
from utils.utils import build_targets, to_cpu, non_max_suppression

import matplotlib.pyplot as plt
import matplotlib.patches as patches


# =============================================================================
# 【模型构建】create_modules: 根据解析后的 .cfg 模块定义列表，构建 nn.ModuleList
# =============================================================================
# 输入: module_defs — parse_model_config 返回的字典列表，每个字典描述网络的一层
# 输出: (hyperparams, module_list)
#   - hyperparams: [net] 段的超参数字典 (channels, height, width 等)
#   - module_list:  nn.ModuleList，包含按顺序排列的各层模块
#
# 支持的层类型（与 .cfg 中的 type 字段对应）:
#   - "convolutional": Conv2d + (可选 BatchNorm2d) + LeakyReLU(0.1)
#   - "maxpool":       MaxPool2d，对 kernel=2, stride=1 的特殊情况用 ZeroPad2d 补边
#   - "upsample":      自定义 Upsample 层（最近邻插值上采样）
#   - "route":         特征拼接层（将多个浅层输出在 channel 维度拼接），用 EmptyLayer 占位
#   - "shortcut":      残差连接层（additive skip connection），用 EmptyLayer 占位
#   - "yolo":          YOLO 检测层，包含 anchor 解析、边界框解码和 loss 计算
#
# 核心机制:
#   - output_filters 列表追踪每层输出通道数，用于后续层的 in_channels 推断
#   - route 层通过 layers 字段指定要拼接的浅层索引（正数/负数均可）
#     例如 layers = "-1,61" → 将前一层和索引61层的输出在 channel 维度拼接
#   - shortcut 层的 filters 直接取被跳连层的输出通道数
# =============================================================================
def create_modules(module_defs):
    """
    Constructs module list of layer blocks from module configuration in module_defs
    """
    # 弹出 [net] 超参数段，剩下的按顺序建层
    hyperparams = module_defs.pop(0)
    # output_filters[0] = 输入图像的通道数（通常是3），后续每层追加自己的输出通道数
    output_filters = [int(hyperparams["channels"])]
    module_list = nn.ModuleList()
    for module_i, module_def in enumerate(module_defs):
        modules = nn.Sequential()

        # ---- 【卷积层】Conv2d + BatchNorm + LeakyReLU ----
        if module_def["type"] == "convolutional":
            bn = int(module_def["batch_normalize"])
            filters = int(module_def["filters"])
            kernel_size = int(module_def["size"])
            # 使用 "same" padding: kernel_size // 2，保证输出尺寸不变（stride=1 时）
            pad = (kernel_size - 1) // 2
            modules.add_module(
                f"conv_{module_i}",
                nn.Conv2d(
                    in_channels=output_filters[-1],
                    out_channels=filters,
                    kernel_size=kernel_size,
                    stride=int(module_def["stride"]),
                    padding=pad,
                    bias=not bn,  # 有 BN 时卷积层不需要 bias
                ),
            )
            if bn:
                # YOLOv3 使用 momentum=0.9, eps=1e-5 的 BN
                modules.add_module(f"batch_norm_{module_i}", nn.BatchNorm2d(filters, momentum=0.9, eps=1e-5))
            if module_def["activation"] == "leaky":
                # YOLOv3 统一使用 LeakyReLU(0.1) 激活
                modules.add_module(f"leaky_{module_i}", nn.LeakyReLU(0.1))

        # ---- 【最大池化层】用于 Darknet-53 早期的下采样 ----
        elif module_def["type"] == "maxpool":
            kernel_size = int(module_def["size"])
            stride = int(module_def["stride"])
            # 对 kernel=2, stride=1 的特殊情况，先补零再池化以保持尺寸
            if kernel_size == 2 and stride == 1:
                modules.add_module(f"_debug_padding_{module_i}", nn.ZeroPad2d((0, 1, 0, 1)))
            maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=int((kernel_size - 1) // 2))
            modules.add_module(f"maxpool_{module_i}", maxpool)

        # ---- 【上采样层】用于 FPN 特征金字塔中，将高层特征上采样与浅层拼接 ----
        elif module_def["type"] == "upsample":
            upsample = Upsample(scale_factor=int(module_def["stride"]), mode="nearest")
            modules.add_module(f"upsample_{module_i}", upsample)

        # ---- 【路由层 Route】在 channel 维度拼接多个浅层特征图 ----
        # YOLOv3 中用于将上采样后的高层语义特征与浅层细节特征融合
        elif module_def["type"] == "route":
            layers = [int(x) for x in module_def["layers"].split(",")]
            # 将各浅层的输出通道数相加，得到本层输出通道数
            filters = sum([output_filters[1:][i] for i in layers])
            modules.add_module(f"route_{module_i}", EmptyLayer())

        # ---- 【残差连接层 Shortcut】逐元素相加 (additive skip connection) ----
        # 类似 ResNet 的残差结构，缓解深层网络梯度消失
        elif module_def["type"] == "shortcut":
            filters = output_filters[1:][int(module_def["from"])]
            modules.add_module(f"shortcut_{module_i}", EmptyLayer())

        # ---- 【YOLO 检测层】核心输出层，包含 anchor 与 loss 逻辑 ----
        elif module_def["type"] == "yolo":
            anchor_idxs = [int(x) for x in module_def["mask"].split(",")]
            # Extract anchors
            anchors = [int(x) for x in module_def["anchors"].split(",")]
            anchors = [(anchors[i], anchors[i + 1]) for i in range(0, len(anchors), 2)]
            # mask 指定当前检测层使用哪几个 anchor（把 9 个 anchor 分给 3 个尺度）
            anchors = [anchors[i] for i in anchor_idxs]
            num_classes = int(module_def["classes"])
            img_size = int(hyperparams["height"])
            # Define detection layer
            yolo_layer = YOLOLayer(anchors, num_classes, img_size)
            modules.add_module(f"yolo_{module_i}", yolo_layer)
        # Register module list and number of output filters
        module_list.append(modules)
        output_filters.append(filters)

    return hyperparams, module_list


# =============================================================================
# 【辅助层】Upsample: 自定义上采样层，替代已废弃的 nn.Upsample
# =============================================================================
class Upsample(nn.Module):
    """ nn.Upsample is deprecated """

    def __init__(self, scale_factor, mode="nearest"):
        super(Upsample, self).__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        # 使用 F.interpolate 进行上采样，mode 默认为 "nearest"（最近邻插值）
        x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        return x


# =============================================================================
# 【辅助层】EmptyLayer: 占位符，用于 route 和 shortcut 类型的层
# =============================================================================
# 这些层的实际操作在 Darknet.forward() 中通过 Python 逻辑实现，
# 不需要可学习的参数，所以用空层占位。
class EmptyLayer(nn.Module):
    """Placeholder for 'route' and 'shortcut' layers"""

    def __init__(self):
        super(EmptyLayer, self).__init__()


# =============================================================================
# 【核心检测层】YOLOLayer: YOLOv3 的检测头
# =============================================================================
# 功能概述:
#   1. 【模型推理】前向传播时，将卷积输出 (B, (5+C)*A, G, G) 解码为边界框坐标
#      解码公式:
#        bx = sigmoid(tx) + cx        # 预测框中心 x = sigmoid(预测偏移) + 网格左上角 x
#        by = sigmoid(ty) + cy        # 预测框中心 y = sigmoid(预测偏移) + 网格左上角 y
#        bw = pw * exp(tw)            # 预测框宽度 = anchor 宽度 * exp(预测值)
#        bh = ph * exp(th)            # 预测框高度 = anchor 高度 * exp(预测值)
#      objectness = sigmoid(to)       # 置信度
#      class_prob = sigmoid(tc)       # 类别概率（多标签分类，非 softmax）
#   2. 【损失计算】训练时，通过 build_targets 与 GT 匹配，计算:
#      - 坐标损失 (MSE): 仅对正样本计算 x, y, w, h
#      - 置信度损失 (BCE): 正样本 (obj) + 负样本 (noobj)，权重 1:100
#      - 类别损失 (BCE): 仅对正样本计算
# =============================================================================
class YOLOLayer(nn.Module):
    """Detection layer"""

    def __init__(self, anchors, num_classes, img_dim=416):
        super(YOLOLayer, self).__init__()
        self.anchors = anchors           # 当前尺度使用的 anchor 列表，如 [(10,13), (16,30), (33,23)]
        self.num_anchors = len(anchors)  # 每个尺度的 anchor 数量（YOLOv3 中为 3）
        self.num_classes = num_classes   # 类别数（COCO: 80, 自定义数据集可变）
        self.ignore_thres = 0.5          # IoU 阈值：高于此值的预测框在 noobj 损失中忽略（不惩罚）
        self.mse_loss = nn.MSELoss()     # 坐标回归使用均方误差损失
        self.bce_loss = nn.BCELoss()     # 置信度和类别使用二值交叉熵损失
        self.obj_scale = 1               # 正样本置信度损失的权重
        self.noobj_scale = 100           # 负样本置信度损失的权重（远大于正样本，论文中 λ_noobj）
        self.metrics = {}                # 训练指标字典
        self.img_dim = img_dim           # 输入图像尺寸
        self.grid_size = 0               # 当前特征图的网格尺寸

    # -------------------------------------------------------------------------
    # 【后处理】compute_grid_offsets: 预计算网格偏移和缩放后的 anchor
    # -------------------------------------------------------------------------
    # 为每个 grid cell 生成 (cx, cy) 坐标偏移，以及按 stride 缩放后的 anchor 宽高
    # 这些值在推理和训练时分别与 sigmoid(tx,ty) 和 exp(tw,th) 组合，得到最终边界框
    def compute_grid_offsets(self, grid_size, cuda=True):
        self.grid_size = grid_size
        g = self.grid_size
        FloatTensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
        # stride: 输入图像尺寸 / 特征图尺寸，用于将网格坐标映射回原图
        self.stride = self.img_dim / self.grid_size
        # Calculate offsets for each grid
        # grid_x: shape (1, 1, G, G)，每列值相同，表示每个 cell 的 x 偏移
        self.grid_x = torch.arange(g).repeat(g, 1).view([1, 1, g, g]).type(FloatTensor)
        # grid_y: shape (1, 1, G, G)，每行值相同，表示每个 cell 的 y 偏移
        self.grid_y = torch.arange(g).repeat(g, 1).t().view([1, 1, g, g]).type(FloatTensor)
        # 将 anchor 从原图尺寸缩放到特征图尺寸 (除以 stride)
        self.scaled_anchors = FloatTensor([(a_w / self.stride, a_h / self.stride) for a_w, a_h in self.anchors])
        # anchor_w, anchor_h: shape (1, num_anchors, 1, 1) 方便广播
        self.anchor_w = self.scaled_anchors[:, 0:1].view((1, self.num_anchors, 1, 1))
        self.anchor_h = self.scaled_anchors[:, 1:2].view((1, self.num_anchors, 1, 1))

    # -------------------------------------------------------------------------
    # 【模型推理 / 损失计算】forward: YOLO 检测层的前向传播
    # -------------------------------------------------------------------------
    # 输入:
    #   x:       特征图张量，shape (B, A*(5+C), G, G)
    #   targets: 训练标签，shape (N, 6)，每行 [batch_idx, class, cx, cy, w, h]（归一化坐标）
    #            targets=None 时仅推理，targets 存在时同时返回 loss
    #   img_dim: 输入图像的尺寸（可能因多尺度训练而变化）
    # 输出:
    #   - 推理模式: (output, 0)，output shape (B, A*G*G, 4+1+C)
    #   - 训练模式: (output, total_loss)
    def forward(self, x, targets=None, img_dim=None):

        # Tensors for cuda support — 根据输入张量所在设备动态选择张量类型
        FloatTensor = torch.cuda.FloatTensor if x.is_cuda else torch.FloatTensor
        LongTensor = torch.cuda.LongTensor if x.is_cuda else torch.LongTensor
        ByteTensor = torch.cuda.ByteTensor if x.is_cuda else torch.ByteTensor

        self.img_dim = img_dim
        num_samples = x.size(0)      # batch size
        grid_size = x.size(2)        # 特征图尺寸 G (如 13, 26, 52)

        # ---- 重塑预测张量为 (B, A, G, G, 5+C) ----
        # 原始形状 (B, A*(5+C), G, G) → view → permute → (B, A, G, G, 5+C)
        prediction = (
            x.view(num_samples, self.num_anchors, self.num_classes + 5, grid_size, grid_size)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )

        # ---- 【解码】从预测值获取各分量 ----
        # Get outputs
        x = torch.sigmoid(prediction[..., 0])  # Center x — sigmoid 将 tx 约束到 (0,1)，表示在 grid cell 内的相对偏移
        y = torch.sigmoid(prediction[..., 1])  # Center y
        w = prediction[..., 2]                 # Width — 不经过 sigmoid，直接预测 log(宽高比)
        h = prediction[..., 3]                 # Height
        pred_conf = torch.sigmoid(prediction[..., 4])  # Conf — sigmoid 输出 (0,1) 置信度
        pred_cls = torch.sigmoid(prediction[..., 5:])  # Cls pred. — 多标签分类，每类独立 sigmoid

        # 如果 grid_size 变化（多尺度训练），重新计算网格偏移
        # If grid size does not match current we compute new offsets
        if grid_size != self.grid_size:
            self.compute_grid_offsets(grid_size, cuda=x.is_cuda)

        # ---- 将预测的偏移量转换为原图上的边界框坐标 ----
        # Add offset and scale with anchors
        pred_boxes = FloatTensor(prediction[..., :4].shape)
        pred_boxes[..., 0] = x.data + self.grid_x         # bx = sigmoid(tx) + cx
        pred_boxes[..., 1] = y.data + self.grid_y         # by = sigmoid(ty) + cy
        pred_boxes[..., 2] = torch.exp(w.data) * self.anchor_w  # bw = pw * exp(tw)
        pred_boxes[..., 3] = torch.exp(h.data) * self.anchor_h  # bh = ph * exp(th)

        # ---- 拼接最终输出: (框坐标 * stride, 置信度, 类别分数) ----
        # 乘以 stride 把特征图坐标映射回原图像素坐标
        output = torch.cat(
            (
                pred_boxes.view(num_samples, -1, 4) * self.stride,
                pred_conf.view(num_samples, -1, 1),
                pred_cls.view(num_samples, -1, self.num_classes),
            ),
            -1,
        )

        # ---- 推理模式：直接返回输出 ----
        if targets is None:
            return output, 0
        # ---- 训练模式：计算损失 ----
        else:
            # 【后处理】build_targets: 构建训练目标
            # 返回:
            #   - obj_mask:   哪些 anchor 与 GT 匹配（正样本）
            #   - noobj_mask: 哪些 anchor 应作为负样本（且不高于 ignore_thres）
            #   - tx, ty, tw, th: GT 的目标回归值
            #   - tcls:       GT 的 one-hot 类别标签
            #   - tconf:      目标置信度（正样本=1, 负样本=0）
            iou_scores, class_mask, obj_mask, noobj_mask, tx, ty, tw, th, tcls, tconf = build_targets(
                pred_boxes=pred_boxes,
                pred_cls=pred_cls,
                target=targets,
                anchors=self.scaled_anchors,
                ignore_thres=self.ignore_thres,
            )

            # ---- 【损失计算】损失函数详解 ----
            # Loss : Mask outputs to ignore non-existing objects (except with conf. loss)
            # 1. 坐标回归损失 (MSE) — 仅对正样本
            loss_x = self.mse_loss(x[obj_mask], tx[obj_mask])
            loss_y = self.mse_loss(y[obj_mask], ty[obj_mask])
            loss_w = self.mse_loss(w[obj_mask], tw[obj_mask])
            loss_h = self.mse_loss(h[obj_mask], th[obj_mask])
            # 2. 置信度损失 (BCE) — 正样本 + 负样本
            #    obj_scale=1, noobj_scale=100 体现对无目标区域的强力抑制
            loss_conf_obj = self.bce_loss(pred_conf[obj_mask], tconf[obj_mask])
            loss_conf_noobj = self.bce_loss(pred_conf[noobj_mask], tconf[noobj_mask])
            loss_conf = self.obj_scale * loss_conf_obj + self.noobj_scale * loss_conf_noobj
            # 3. 类别损失 (BCE) — 仅对正样本做多标签二值交叉熵
            loss_cls = self.bce_loss(pred_cls[obj_mask], tcls[obj_mask])
            # 总损失: 坐标 + 置信度 + 类别
            total_loss = loss_x + loss_y + loss_w + loss_h + loss_conf + loss_cls

            # ---- 【训练指标】计算 mAP 相关指标用于监控训练 ----
            # Metrics
            cls_acc = 100 * class_mask[obj_mask].mean()       # 分类准确率 (%)
            conf_obj = pred_conf[obj_mask].mean()              # 正样本平均置信度
            conf_noobj = pred_conf[noobj_mask].mean()          # 负样本平均置信度
            conf50 = (pred_conf > 0.5).float()                 # 置信度 > 0.5 的掩码
            iou50 = (iou_scores > 0.5).float()                 # IoU > 0.5 的掩码
            iou75 = (iou_scores > 0.75).float()                # IoU > 0.75 的掩码
            detected_mask = conf50 * class_mask * tconf        # 同时满足: 置信度>0.5 + 类别正确 + 正样本
            # 精确率 = TP / (TP + FP)，+1e-16 防止除零
            precision = torch.sum(iou50 * detected_mask) / (conf50.sum() + 1e-16)
            # 召回率@0.5 = TP / 总正样本数
            recall50 = torch.sum(iou50 * detected_mask) / (obj_mask.sum() + 1e-16)
            # 召回率@0.75（更严格的 IoU 阈值）
            recall75 = torch.sum(iou75 * detected_mask) / (obj_mask.sum() + 1e-16)

            self.metrics = {
                "loss": to_cpu(total_loss).item(),
                "x": to_cpu(loss_x).item(),
                "y": to_cpu(loss_y).item(),
                "w": to_cpu(loss_w).item(),
                "h": to_cpu(loss_h).item(),
                "conf": to_cpu(loss_conf).item(),
                "cls": to_cpu(loss_cls).item(),
                "cls_acc": to_cpu(cls_acc).item(),
                "recall50": to_cpu(recall50).item(),
                "recall75": to_cpu(recall75).item(),
                "precision": to_cpu(precision).item(),
                "conf_obj": to_cpu(conf_obj).item(),
                "conf_noobj": to_cpu(conf_noobj).item(),
                "grid_size": grid_size,
            }

            return output, total_loss


# =============================================================================
# 【核心网络】Darknet: YOLOv3 的目标检测主干网络
# =============================================================================
# 功能概述:
#   1. 【模型加载】通过 .cfg 配置文件构建完整的 YOLOv3 网络
#   2. 【模型推理】forward() 执行前向传播，返回多尺度检测结果
#   3. 【模型加载】load_darknet_weights() 从 .weights 二进制文件加载预训练权重
#   4. save_darknet_weights() 将当前权重保存为 .weights 文件
#
# 网络结构（YOLOv3 标准）:
#   - 骨干网络: Darknet-53（53层卷积，穿插 shortcut 残差连接）
#   - 多尺度检测头 (FPN):
#       - 尺度1: 13×13 特征图 → stride=32，检测大目标
#       - 尺度2: 26×26 特征图 → stride=16，检测中目标
#       - 尺度3: 52×52 特征图 → stride=8，  检测小目标
#   - 每个尺度使用 3 个 anchor，共 9 个 anchor
# =============================================================================
class Darknet(nn.Module):
    """YOLOv3 object detection model"""

    def __init__(self, config_path, img_size=416):
        super(Darknet, self).__init__()
        # 【模型加载】解析 .cfg 配置文件
        self.module_defs = parse_model_config(config_path)
        # 【模型加载】根据配置构建各层模块
        self.hyperparams, self.module_list = create_modules(self.module_defs)
        # 收集所有 YOLOLayer 实例（用于获取训练指标等）
        self.yolo_layers = [layer[0] for layer in self.module_list if hasattr(layer[0], "metrics")]
        self.img_size = img_size
        self.seen = 0  # 训练时见过的图像数（从权重文件头部读取）
        # 权重文件头部信息: [version, minor, patch, seen, 0]
        self.header_info = np.array([0, 0, 0, self.seen, 0], dtype=np.int32)

    # -------------------------------------------------------------------------
    # 【模型推理】forward: 完整网络的前向传播
    # -------------------------------------------------------------------------
    # 输入:
    #   x:       输入图像张量，shape (B, 3, H, W)，像素值范围 [0,1] 或 [0,255]
    #   targets: 训练标签（可选），传递到各 YOLOLayer 计算 loss
    # 输出:
    #   - 推理: yolo_outputs，shape (B, A_all*G_all, 4+1+C)
    #   - 训练: (loss, yolo_outputs)，loss 为三个尺度损失之和
    #
    # 前向流程:
    #   遍历 module_list 中的每一层:
    #     - conv/upsample/maxpool → 直接执行
    #     - route → 从 layer_outputs 中取出对应层，在 channel 维度拼接
    #     - shortcut → 从 layer_outputs 中取出对应层，逐元素相加
    #     - yolo → 调用 YOLOLayer.forward，收集输出和 loss
    def forward(self, x, targets=None):
        img_dim = x.shape[2]  # 假设输入为正方形 (H == W)
        loss = 0
        layer_outputs, yolo_outputs = [], []
        for i, (module_def, module) in enumerate(zip(self.module_defs, self.module_list)):
            if module_def["type"] in ["convolutional", "upsample", "maxpool"]:
                # 普通层：直接前向传播
                x = module(x)
            elif module_def["type"] == "route":
                # route 层: 在 channel 维度拼接多个浅层特征图
                # layers 可以是 "-1,61" 这样的字符串，split 后解析为整数索引
                x = torch.cat([layer_outputs[int(layer_i)] for layer_i in module_def["layers"].split(",")], 1)
            elif module_def["type"] == "shortcut":
                # shortcut 层: 残差连接（逐元素相加）
                # from 字段指定跳连的目标层索引（负数相对于当前层，如 -3 表示往前3层）
                layer_i = int(module_def["from"])
                x = layer_outputs[-1] + layer_outputs[layer_i]
            elif module_def["type"] == "yolo":
                # YOLO 检测层: 返回 (output, layer_loss)
                x, layer_loss = module[0](x, targets, img_dim)
                loss += layer_loss
                yolo_outputs.append(x)
            # 每层输出保存到 layer_outputs，供后续 route/shortcut 层访问
            layer_outputs.append(x)
        # 将所有 YOLO 尺度的输出在第二个维度（检测框维度）拼接
        yolo_outputs = to_cpu(torch.cat(yolo_outputs, 1))
        return yolo_outputs if targets is None else (loss, yolo_outputs)

    # -------------------------------------------------------------------------
    # 【模型加载】load_darknet_weights: 从二进制 .weights 文件加载预训练权重
    # -------------------------------------------------------------------------
    # .weights 文件格式（与 Darknet 原始 C 实现兼容）:
    #   头部: 5 个 int32 — [major, minor, revision, seen, 0]
    #   权重: 剩余所有数据为 float32，按层顺序排列
    #     卷积层(有BN): bias → weight → running_mean → running_var → conv_weight
    #     卷积层(无BN): bias → conv_weight
    #
    # cutoff 机制:
    #   - 如果加载的是 darknet53.conv.74 (ImageNet 预训练骨干)，只加载前 75 层
    #   - 这样可以只初始化骨干网络，检测头随机初始化
    def load_darknet_weights(self, weights_path):
        """Parses and loads the weights stored in 'weights_path'"""

        # Open the weights file
        with open(weights_path, "rb") as f:
            header = np.fromfile(f, dtype=np.int32, count=5)  # First five are header values
            self.header_info = header  # Needed to write header when saving weights
            self.seen = header[3]  # number of images seen during training
            weights = np.fromfile(f, dtype=np.float32)  # The rest are weights

        # 如果是 ImageNet 预训练权重文件，只加载骨干网络 (前75层)
        # Establish cutoff for loading backbone weights
        cutoff = None
        if "darknet53.conv.74" in weights_path:
            cutoff = 75

        ptr = 0  # 权重数组的读取指针
        for i, (module_def, module) in enumerate(zip(self.module_defs, self.module_list)):
            if i == cutoff:
                break
            if module_def["type"] == "convolutional":
                conv_layer = module[0]
                if module_def["batch_normalize"]:
                    # ---- 加载 BN 层参数 ----
                    # Load BN bias, weights, running mean and running variance
                    bn_layer = module[1]
                    num_b = bn_layer.bias.numel()  # Number of biases
                    # Bias
                    bn_b = torch.from_numpy(weights[ptr : ptr + num_b]).view_as(bn_layer.bias)
                    bn_layer.bias.data.copy_(bn_b)
                    ptr += num_b
                    # Weight (BN 的 gamma)
                    bn_w = torch.from_numpy(weights[ptr : ptr + num_b]).view_as(bn_layer.weight)
                    bn_layer.weight.data.copy_(bn_w)
                    ptr += num_b
                    # Running Mean
                    bn_rm = torch.from_numpy(weights[ptr : ptr + num_b]).view_as(bn_layer.running_mean)
                    bn_layer.running_mean.data.copy_(bn_rm)
                    ptr += num_b
                    # Running Var
                    bn_rv = torch.from_numpy(weights[ptr : ptr + num_b]).view_as(bn_layer.running_var)
                    bn_layer.running_var.data.copy_(bn_rv)
                    ptr += num_b
                else:
                    # 无 BN 时加载卷积 bias
                    # Load conv. bias
                    num_b = conv_layer.bias.numel()
                    conv_b = torch.from_numpy(weights[ptr : ptr + num_b]).view_as(conv_layer.bias)
                    conv_layer.bias.data.copy_(conv_b)
                    ptr += num_b
                # ---- 加载卷积层权重 ----
                # Load conv. weights
                num_w = conv_layer.weight.numel()
                conv_w = torch.from_numpy(weights[ptr : ptr + num_w]).view_as(conv_layer.weight)
                conv_layer.weight.data.copy_(conv_w)
                ptr += num_w

    # -------------------------------------------------------------------------
    # 【权重保存】save_darknet_weights: 将模型权重保存为 .weights 二进制文件
    # -------------------------------------------------------------------------
    def save_darknet_weights(self, path, cutoff=-1):
        """
            @:param path    - path of the new weights file
            @:param cutoff  - save layers between 0 and cutoff (cutoff = -1 -> all are saved)
        """
        fp = open(path, "wb")
        self.header_info[3] = self.seen
        self.header_info.tofile(fp)

        # Iterate through layers
        for i, (module_def, module) in enumerate(zip(self.module_defs[:cutoff], self.module_list[:cutoff])):
            if module_def["type"] == "convolutional":
                conv_layer = module[0]
                # If batch norm, load bn first
                if module_def["batch_normalize"]:
                    bn_layer = module[1]
                    bn_layer.bias.data.cpu().numpy().tofile(fp)
                    bn_layer.weight.data.cpu().numpy().tofile(fp)
                    bn_layer.running_mean.data.cpu().numpy().tofile(fp)
                    bn_layer.running_var.data.cpu().numpy().tofile(fp)
                # Load conv bias
                else:
                    conv_layer.bias.data.cpu().numpy().tofile(fp)
                # Load conv weights
                conv_layer.weight.data.cpu().numpy().tofile(fp)

        fp.close()
