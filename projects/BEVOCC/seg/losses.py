# ------------------------------------------------------------------------
# SegDiceLoss —— 多分类语义分割 Dice 损失（softmax 概率版，支持 ignore）
#
# 与 mmdet 的 DiceLoss 不同（那是二分类 sigmoid、无 ignore_index、按 mask
# 用途设计）；本实现针对互斥类别语义分割：
#   对每个类在"有效像素"上算 soft Dice：
#       dice_c = (2*Σ p_c*g_c + smooth) / (Σ p_c + Σ g_c + smooth)
#   p_c = softmax 概率，g_c = one-hot GT。
# 最终对"GT 中出现过"的类平均（空类不计入，避免偏向）。
#
# 为什么用 Dice（配合 CE）：
#   - 区域型损失对"连片一致的预测"打分更高，天然抑制逐像素碎片化
#     （如 floor 这种大面积连续区域被割成小块的问题）；
#   - 每个类独立归一化，缓解长尾类别（rare class）被大像素类淹没。
# ------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import sigmoid_focal_loss as _sigmoid_focal_loss

from mmdet.models.losses.utils import weight_reduce_loss
from mmdet3d.registry import MODELS


@MODELS.register_module()
class SegDiceLoss(nn.Module):
    """多分类语义分割 Dice 损失。

    Args:
        ignore_index (int): 忽略像素值（不参与分子/分母），默认 255。
        smooth (float): Dice 平滑项，默认 1.0（与常见 DiceLoss 一致，
            避免 0/0）。
        loss_weight (float): 损失权重。
    """

    def __init__(self, ignore_index=255, smooth=1.0, loss_weight=1.0):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        """pred: (B,C,H,W) logits; target: (B,H,W) int64（含 ignore_index）。"""
        valid = target != self.ignore_index
        if not valid.any():
            return pred.sum() * 0.0
        C = pred.shape[1]
        t = target.clamp(min=0, max=C - 1)
        prob = pred.softmax(dim=1)
        onehot = F.one_hot(t, C).permute(0, 3, 1, 2).float()  # (B,C,H,W)
        m = valid.unsqueeze(1).float()

        inter = (prob * onehot * m).sum(dim=(0, 2, 3))  # (C,)
        den = ((prob + onehot) * m).sum(dim=(0, 2, 3))  # (C,)
        dice = (2.0 * inter + self.smooth) / (den + self.smooth)  # (C,)

        # 只对 GT 中出现过的类计 1-dice 并平均（空类 dice=1，不计入）
        present = (onehot * m).sum(dim=(0, 2, 3)) > 0
        loss = (1.0 - dice)
        if present.any():
            loss = loss[present].mean()
        else:
            loss = loss.mean()
        return loss * self.loss_weight


# ------------------------------------------------------------------------
# FocalLoss —— sigmoid（多标签二分类）Focal 损失 —— 移植自 mmseg 完整版
#   mmsegmentation/mmseg/models/losses/focal_loss.py
#   （mmdet 自带 FocalLoss 只支持 sigmoid 且无 ignore_index/class_weight/
#    valid_mask/avg_factor，故替换为本 mmseg 完整实现；mmseg 未安装则移植）。
#
# 与 softmax 互斥版（早先自写 SegFocalLoss）的区别：
#   - 每个类 = 独立的二分类（"是不是该类"），每像素产生 C 个 focal 项；
#     alpha ∈ [0,1] 逐类控制该二分类"正/负"权重（列表时），class_weight 逐类
#     整列缩放（正负同乘）；
#   - 支持 ignore_index / valid_mask / avg_factor / reduction；
#   - CUDA 训练走 mmcv.ops.sigmoid_focal_loss 编译核（更快），无 CUDA 回退
#     py_sigmoid_focal_loss。
#   - 与本仓库 decode head 约定（loss(seg_logits, gt) 只传两参）对齐：把 mmseg
#     仅在 forward 里的 ignore_index 提升到 __init__ 保存。
# 注意 loss 数值口径：sigmoid 下每像素 C 项再 mean，比 softmax 版数值更大，
# 不可跨口径直接比较（看 val 指标而非 loss 绝对值）。
# ------------------------------------------------------------------------


def py_sigmoid_focal_loss(pred,
                          target,
                          one_hot_target=None,
                          weight=None,
                          gamma=2.0,
                          alpha=0.5,
                          class_weight=None,
                          valid_mask=None,
                          reduction='mean',
                          avg_factor=None):
    """PyTorch 版 sigmoid focal loss（无 CUDA 时的回退实现）。

    Args:
        pred (Tensor): (N, C) logits。
        target (Tensor): (N, C) 多热标签（0/1）。
        alpha (float | list): 正样本权重 ∈[0,1]；列表=逐类。
        class_weight (list | None): 逐类整列缩放（长度=C）。
        valid_mask (Tensor | None): (N,1)，1=有效。
    """
    if isinstance(alpha, list):
        alpha = pred.new_tensor(alpha)
    pred_sigmoid = pred.sigmoid()
    target = target.type_as(pred)
    one_minus_pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
    focal_weight = (alpha * target + (1 - alpha) *
                    (1 - target)) * one_minus_pt.pow(gamma)

    loss = F.binary_cross_entropy_with_logits(
        pred, target, reduction='none') * focal_weight
    final_weight = torch.ones(1, pred.size(1)).type_as(loss)
    if weight is not None:
        if weight.shape != loss.shape and weight.size(0) == loss.size(0):
            weight = weight.view(-1, 1)
        assert weight.dim() == loss.dim()
        final_weight = final_weight * weight
    if class_weight is not None:
        final_weight = final_weight * pred.new_tensor(class_weight)
    if valid_mask is not None:
        final_weight = final_weight * valid_mask
    loss = weight_reduce_loss(loss, final_weight, reduction, avg_factor)
    return loss


def sigmoid_focal_loss(pred,
                       target,
                       one_hot_target,
                       weight=None,
                       gamma=2.0,
                       alpha=0.5,
                       class_weight=None,
                       valid_mask=None,
                       reduction='mean',
                       avg_factor=None):
    """CUDA 版 sigmoid focal loss 包装（mmcv.ops.sigmoid_focal_loss）。

    Args:
        pred (Tensor): (N, C) logits。
        target (Tensor): (N,) 类别索引（int64）。
        one_hot_target (Tensor): (N, C) 多热标签（alpha 为列表时用于后乘）。
    """
    # Function.apply 不接受关键字参数，故不能套 weighted_loss 装饰器
    final_weight = torch.ones(1, pred.size(1)).type_as(pred)
    if isinstance(alpha, list):
        # mmcv kernel 的 alpha 只接受标量；列表时置 0.5 并在外部按类乘 (N,C)
        # 权重（乘 2 抵消内核里 alpha=0.5 的效果）。
        loss = _sigmoid_focal_loss(pred.contiguous(), target.contiguous(),
                                   gamma, 0.5, None, 'none') * 2
        alpha = pred.new_tensor(alpha)
        final_weight = final_weight * (
            alpha * one_hot_target + (1 - alpha) * (1 - one_hot_target))
    else:
        loss = _sigmoid_focal_loss(pred.contiguous(), target.contiguous(),
                                   gamma, alpha, None, 'none')
    if weight is not None:
        if weight.shape != loss.shape and weight.size(0) == loss.size(0):
            weight = weight.view(-1, 1)
        assert weight.dim() == loss.dim()
        final_weight = final_weight * weight
    if class_weight is not None:
        final_weight = final_weight * pred.new_tensor(class_weight)
    if valid_mask is not None:
        final_weight = final_weight * valid_mask
    loss = weight_reduce_loss(loss, final_weight, reduction, avg_factor)
    return loss


@MODELS.register_module()
class FocalLoss(nn.Module):
    """多分类语义分割 Focal 损失（sigmoid 版，移植自 mmseg，完整实现）。

    Args:
        use_sigmoid (bool): 仅支持 True（sigmoid focal）。
        gamma (float): 聚焦参数，默认 2.0。
        alpha (float | list[float]): 逐类"正样本"权重 ∈[0,1]（列表长度=C）；
            默认 0.5（该二分类正负均等）。
        reduction (str): 'mean' | 'sum' | 'none'，默认 'mean'。
        class_weight (list[float] | None): 逐类整列缩放（长度=C），默认 None。
        loss_weight (float): 总权重，默认 1.0。
        ignore_index (int): 忽略像素值，默认 255。
        loss_name (str): 默认 'loss_focal'。
    """

    def __init__(self,
                 use_sigmoid=True,
                 gamma=2.0,
                 alpha=0.5,
                 reduction='mean',
                 class_weight=None,
                 loss_weight=1.0,
                 ignore_index=255,
                 loss_name='loss_focal'):
        super().__init__()
        assert use_sigmoid is True, \
            'AssertionError: Only sigmoid focal loss supported now.'
        assert reduction in ('none', 'mean', 'sum'), \
            "AssertionError: reduction should be 'none', 'mean' or 'sum'"
        assert isinstance(alpha, (float, list)), \
            'AssertionError: alpha should be of type float'
        assert isinstance(gamma, float), \
            'AssertionError: gamma should be of type float'
        assert isinstance(loss_weight, float), \
            'AssertionError: loss_weight should be of type float'
        assert isinstance(loss_name, str), \
            'AssertionError: loss_name should be of type str'
        assert isinstance(class_weight, list) or class_weight is None, \
            'AssertionError: class_weight must be None or of type list'
        self.use_sigmoid = use_sigmoid
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.class_weight = class_weight
        self.loss_weight = loss_weight
        self._loss_name = loss_name
        self._ignore_index = int(ignore_index)

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                ignore_index=None,
                **kwargs):
        """pred: (B,C,H,W) logits; target: (B,H,W) int64（含 ignore 像素）。

        当调用未显式给 ignore_index（本项目 head 只传 pred/target）时，
        使用 __init__ 里的 ignore_index。
        """
        if ignore_index is None:
            ignore_index = self._ignore_index
        assert isinstance(ignore_index, int), \
            'ignore_index must be of type int'
        assert reduction_override in (None, 'none', 'mean', 'sum'), \
            "AssertionError: reduction should be 'none', 'mean' or 'sum'"
        assert pred.shape == target.shape or \
               (pred.size(0) == target.size(0) and
                pred.shape[2:] == target.shape[1:]), \
               "The shape of pred doesn't match the shape of target"

        original_shape = pred.shape

        # [B, C, d_1, ..., d_k] -> [C, N] -> [N, C]
        pred = pred.transpose(0, 1)
        pred = pred.reshape(pred.size(0), -1)
        pred = pred.transpose(0, 1).contiguous()

        if original_shape == target.shape:
            # target 概率型 [B, C, d_1..] -> [N, C]
            target = target.transpose(0, 1)
            target = target.reshape(target.size(0), -1)
            target = target.transpose(0, 1).contiguous()
        else:
            # target 类别索引 [B, d_1..] -> [N, ]
            target = target.view(-1).contiguous()
            valid_mask = (target != ignore_index).view(-1, 1)
            # one_hot 前把 ignore 像素临时置 0，避免越界
            target = torch.where(target == ignore_index, target.new_tensor(0),
                                 target)

        reduction = (
            reduction_override if reduction_override else self.reduction)
        if self.use_sigmoid:
            num_classes = pred.size(1)
            if torch.cuda.is_available() and pred.is_cuda:
                if target.dim() == 1:
                    one_hot_target = F.one_hot(
                        target, num_classes=num_classes + 1)
                    if num_classes == 1:
                        one_hot_target = one_hot_target[:, 1]
                        target = 1 - target
                    else:
                        one_hot_target = one_hot_target[:, :num_classes]
                else:
                    one_hot_target = target
                    target = target.argmax(dim=1)
                    valid_mask = (target != ignore_index).view(-1, 1)
                calculate_loss_func = sigmoid_focal_loss
            else:
                one_hot_target = None
                if target.dim() == 1:
                    target = F.one_hot(target, num_classes=num_classes + 1)
                    if num_classes == 1:
                        target = target[:, 1]
                    else:
                        target = target[:, :num_classes]  # (N,C) 多热
                else:
                    valid_mask = (target.argmax(dim=1) != ignore_index).view(
                        -1, 1)
                calculate_loss_func = py_sigmoid_focal_loss

            loss_cls = self.loss_weight * calculate_loss_func(
                pred,
                target,
                one_hot_target,
                weight,
                gamma=self.gamma,
                alpha=self.alpha,
                class_weight=self.class_weight,
                valid_mask=valid_mask,
                reduction=reduction,
                avg_factor=avg_factor)

            if reduction == 'none':
                # [N, C] -> [B, C, d_1..]
                loss_cls = loss_cls.transpose(0, 1)
                loss_cls = loss_cls.reshape(original_shape[1],
                                            original_shape[0],
                                            *original_shape[2:])
                loss_cls = loss_cls.transpose(0, 1).contiguous()
        else:
            raise NotImplementedError
        return loss_cls

    @property
    def loss_name(self):
        """Loss 名（以 loss_ 开头才会进 backward）。"""
        return self._loss_name
