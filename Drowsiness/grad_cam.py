# ============================================================
# 文件：Drowsiness/grad_cam.py
# 文件用途：Grad-CAM 可视化和 BackPropagation 推理工具
#          BackPropagation 类被 notebook.py 用于模型推理
#          GradCAM 和 GuidedBackPropagation 用于可视化（训练/调试时用）
#
# 上游输入：已训练的 PyTorch 模型实例（nn.Module）
# 下游输出：
#   - BackPropagation: 分类概率和排序后的类别 ID
#   - GradCAM: 类激活热力图
#   - GuidedBackPropagation: 引导反向传播梯度图
#
# 主要依赖：torch, torch.nn, collections.OrderedDict
#
# 来源：https://github.com/kazuto1011/grad-cam-pytorch
# 适用环境：普通电脑和 Jetson 通用
#
# 阅读前提：应先了解 CNN 反向传播和梯度可视化基础
# ============================================================

# see https://github.com/kazuto1011/grad-cam-pytorch

from collections import OrderedDict

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================================================
# 类：_BaseWrapper — Grad-CAM 基类
# 提供 forward（分类推理）和 backward（反向传播）的基础实现
# 子类需要实现 generate() 来生成可视化结果
# ============================================================
class _BaseWrapper(object):
    """
    Please modify forward() and backward() according to your task.
    """

    def __init__(self, model):
        super(_BaseWrapper, self).__init__()
        # 自动获取模型所在设备（CPU 或 GPU）
        self.device = next(model.parameters()).device
        self.model = model
        self.handlers = []  # a set of hook function handlers

    def _encode_one_hot(self, ids):
        """
        将类别 ID 转换为 one-hot 编码
        参数：
            ids: Tensor (N, 1) — 类别索引
        返回：
            Tensor (N, num_classes) — one-hot 向量
        """
        one_hot = torch.zeros_like(self.logits).to(self.device)
        one_hot.scatter_(1, ids, 1.0)
        return one_hot

    def forward(self, image):
        """
        【模型推理】简单分类前向传播
        参数：
            image: Tensor (N, C, H, W) — 输入图像
        返回：
            (probs, ids) — 按概率降序排列的 (概率值, 类别ID)
        副作用：self.logits 和 self.probs 被设置
        """
        self.model.zero_grad()
        self.logits = self.model(image)
        self.probs = F.softmax(self.logits, dim=1)
        return self.probs.sort(dim=1, descending=True)

    def backward(self, ids):
        """
        类别特定的反向传播
        参数：
            ids: Tensor (N, 1) — 目标类别 ID（用于计算梯度）
        Either way works:
        1. self.logits.backward(gradient=one_hot, retain_graph=True)
        2. (self.logits * one_hot).sum().backward(retain_graph=True)
        """
        one_hot = self._encode_one_hot(ids)
        self.logits.backward(gradient=one_hot, retain_graph=True)

    def generate(self):
        raise NotImplementedError

    def remove_hook(self):
        """
        移除所有前向/反向 hook 函数
        """
        for handle in self.handlers:
            handle.remove()


# ============================================================
# 类：BackPropagation — 反向传播包装器（notebook.py 使用此类进行推理）
# 重写 forward 以启用输入图像的梯度计算
# 这使得 notebook.py 可以同时获得分类结果和梯度信息
# ============================================================
class BackPropagation(_BaseWrapper):
    def forward(self, image):
        """
        【模型推理】启用输入梯度计算的前向传播
        参数：
            image: Tensor (N, C, H, W)
        返回：
            (probs, ids) — 分类概率和排序后的类别 ID
        副作用：self.image 保存了启用 requires_grad 的输入副本
        """
        self.image = image.requires_grad_()
        return super(BackPropagation, self).forward(self.image)

    def generate(self):
        """
        生成输入图像的梯度图（用于可视化哪些像素对分类结果贡献最大）
        返回：
            Tensor — 与输入图像相同空间尺寸的梯度图
        """
        gradient = self.image.grad.clone()
        self.image.grad.zero_()
        return gradient


# ============================================================
# 类：GuidedBackPropagation — 引导反向传播
# 只保留正梯度，过滤负梯度
# 论文：https://arxiv.org/pdf/1412.6806.pdf
# ============================================================
class GuidedBackPropagation(BackPropagation):
    """
    "Striving for Simplicity: the All Convolutional Net"
    https://arxiv.org/pdf/1412.6806.pdf
    Look at Figure 1 on page 8.
    """

    def __init__(self, model):
        super(GuidedBackPropagation, self).__init__(model)

        def backward_hook(module, grad_in, grad_out):
            # Cut off negative gradients
            # 截断负梯度：只让正梯度通过 ReLU 层
            if isinstance(module, nn.ReLU):
                return (torch.clamp(grad_in[0], min=0.0),)

        for module in self.model.named_modules():
            self.handlers.append(module[1].register_backward_hook(backward_hook))


# ============================================================
# 类：GradCAM — 类激活映射
# 生成热力图显示图像中哪部分区域对某个分类贡献最大
# 论文：https://arxiv.org/pdf/1610.02391.pdf
# ============================================================
class GradCAM(_BaseWrapper):
    """
    "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
    https://arxiv.org/pdf/1610.02391.pdf
    Look at Figure 2 on page 4
    """

    def __init__(self, model, candidate_layers=None):
        super(GradCAM, self).__init__(model)
        # 存储特征图和梯度的字典
        self.fmap_pool = OrderedDict()
        self.grad_pool = OrderedDict()
        self.candidate_layers = candidate_layers  # list，指定要可视化的层名

        def forward_hook(key):
            def forward_hook_(module, input, output):
                # Save featuremaps
                # 保存指定层的输出特征图
                self.fmap_pool[key] = output.detach()
            return forward_hook_

        def backward_hook(key):
            def backward_hook_(module, grad_in, grad_out):
                # Save the gradients correspond to the featuremaps
                # 保存指定层特征图的梯度
                self.grad_pool[key] = grad_out[0].detach()
            return backward_hook_

        # If any candidates are not specified, the hook is registered to all the layers.
        # 如果未指定候选层，则对所有层注册 hook
        for name, module in self.model.named_modules():
            if self.candidate_layers is None or name in self.candidate_layers:
                self.handlers.append(module.register_forward_hook(forward_hook(name)))
                self.handlers.append(module.register_backward_hook(backward_hook(name)))

    def _find(self, pool, target_layer):
        """
        从特征图/梯度池中查找目标层
        """
        if target_layer in pool.keys():
            return pool[target_layer]
        else:
            raise ValueError("Invalid layer name: {}".format(target_layer))

    def _compute_grad_weights(self, grads):
        """
        计算梯度权重：对梯度做全局平均池化
        返回形状：(N, C, 1, 1)
        """
        return F.adaptive_avg_pool2d(grads, 1)

    def forward(self, image):
        """
        前向传播：记录图像尺寸，然后调用基类 forward
        """
        self.image_shape = image.shape[2:]
        return super(GradCAM, self).forward(image)

    def generate(self, target_layer):
        """
        生成 Grad-CAM 热力图
        参数：
            target_layer: str — 目标卷积层名称
        返回：
            Tensor (N, 1, H, W) — 归一化后的热力图（0-1 范围）
        """
        fmaps = self._find(self.fmap_pool, target_layer)
        grads = self._find(self.grad_pool, target_layer)
        weights = self._compute_grad_weights(grads)

        # 特征图 × 权重 → 热力图
        gcam = torch.mul(fmaps, weights).sum(dim=1, keepdim=True)
        gcam = F.relu(gcam)

        # 上采样到原始图像尺寸
        gcam = F.interpolate(
            gcam, self.image_shape, mode="bilinear", align_corners=False
        )

        # 归一化到 [0, 1]
        B, C, H, W = gcam.shape
        gcam = gcam.view(B, -1)
        gcam -= gcam.min(dim=1, keepdim=True)[0]
        gcam /= gcam.max(dim=1, keepdim=True)[0]
        gcam = gcam.view(B, C, H, W)

        return gcam
