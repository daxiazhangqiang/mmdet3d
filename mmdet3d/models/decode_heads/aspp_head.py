# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------
# ASPPHead —— 移植自 mmsegmentation/mmseg/models/decode_heads/aspp_head.py
# (DeepLabV3 的标准 ASPP 头，按 BEVOCC/MultiHeadDetector 接口适配)
#
# 算子级设计(与 mmseg 一致)：
#   输入：mlvl_feats[in_index] 单层特征 [B,C,H,W]（BEVOCC 中取 FPN out0 = stride4）
#   -> [image_pool: AdaptiveAvgPool2d(1) + 1x1 ConvModule + bilinear 放大到输入]
#   -> 多路并行空洞(ASPPModule)：dilation=1 用 1x1，其余用 3x3(dilation=d, pad=d)
#   -> cat 所有分支 -> bottleneck ConvModule(3x3, BN+ReLU) 压回 channels
#   -> Dropout2d(dropout_ratio, 仅训练期)   [mmseg cls_seg 语义]
#   -> conv_seg Conv1x1(channels -> num_classes)  -> 逐像素 logits
#
# 特点：image_pool 提供"整图全局上下文"（RF=全图），多空洞分支提供多尺度感受野；
# 对比口径(与 FCNHead 移植一致)：标准 mmseg —— 仅 CrossEntropy loss、无 Dice、无 aux。
# 接口对齐 projects/BEVOCC/seg/head.py 的 RGBSegHead，使 mmdet3d.MultiHeadDetector
# 可直接用 head.loss / head.predict / forward(mlvl_feats) 驱动。
# ------------------------------------------------------------------------
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

from mmdet3d.registry import MODELS


@MODELS.register_module()
class ASPPHead(BaseModule):
    """Atrous Spatial Pyramid Pooling head (DeepLabV3, standard mmseg, ported).

    Args:
        in_channels (int): 输入特征通道(所选层的)。
        num_classes (int): 类别数。
        in_index (int): 取 mlvl_feats 的哪一层；BEVOCC 主头取 0(stride4)。
        channels (int): ASPP 各分支/瓶颈中间通道数（控制算力）。
        dilations (tuple[int]): ASPP 并行空洞率；1 表示 1x1 分支（mmseg 语义）。
        enable_image_pool (bool): 是否启用全局平均池化分支(整图上下文)。
        dropout_ratio (float): 分类前 Dropout2d 概率(默认 0.1, mmseg 默认)。
        conv_cfg / norm_cfg / act_cfg: ConvModule 配置(norm_cfg=None=无 BN)。
        ignore_index (int): CE 忽略标签(默认 255)。
        align_corners (bool): bilinear 上采样/放大 align_corners(默认 False)。
        loss_decode (dict): 仅 CrossEntropy(标准 mmseg 口径)。
        train_cfg / test_cfg: 兼容 MultiHeadDetector 传入(本头不使用)。
    """

    def __init__(self,
                 in_channels=128,
                 channels=128,
                 num_classes=19,
                 in_index=0,
                 dilations=(1, 6, 12, 18),
                 enable_image_pool=True,
                 dropout_ratio=0.1,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 ignore_index=255,
                 align_corners=False,
                 loss_decode=dict(
                     type='mmdet.CrossEntropyLoss',
                     ignore_index=255,
                     loss_weight=1.0,
                     avg_non_ignore=True),
                 init_cfg=dict(
                     type='Normal',
                     std=0.01,
                     override=dict(name='conv_seg')),
                 train_cfg=None,
                 test_cfg=None):
        super().__init__(init_cfg=init_cfg)
        assert isinstance(dilations, (list, tuple)) and len(dilations) > 0
        assert isinstance(in_index, int), \
            f'BEVOCC ASPPHead 仅支持单层 in_index(int)，got {in_index}'
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.in_index = in_index
        # 与 RGBSegHead 对齐的判别属性：infer_video_frames.py 用
        # `hasattr(head, 'seg_level')` 区分分割头与 BEVOCC 头。
        self.seg_level = in_index
        self.dilations = dilations
        self.enable_image_pool = enable_image_pool
        self.dropout_ratio = dropout_ratio
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.ignore_index = ignore_index
        self.align_corners = align_corners
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        # ---- loss：仅 CrossEntropy（标准 mmseg 口径，无 Dice/无 aux）----
        if isinstance(loss_decode, dict):
            self.loss_decode = MODELS.build(loss_decode)
        elif isinstance(loss_decode, (list, tuple)):
            self.loss_decode = nn.ModuleList(
                [MODELS.build(l) for l in loss_decode])
        else:
            raise TypeError(f'loss_decode 应为 dict 或序列，got {loss_decode}')

        self._init_layers()

    def _init_layers(self):
        # 全局上下文分支：GAP(1x1) + 1x1 conv，再 bilinear 放大回输入尺寸
        if self.enable_image_pool:
            self.image_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                ConvModule(
                    self.in_channels,
                    self.channels,
                    1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        # 并行空洞分支：dilation==1 用 1x1；>1 用 3x3(padding=dilation)
        self.aspp_convs = nn.ModuleList()
        for dilation in self.dilations:
            kernel = 1 if dilation == 1 else 3
            padding = 0 if dilation == 1 else dilation
            self.aspp_convs.append(
                ConvModule(
                    self.in_channels,
                    self.channels,
                    kernel,
                    dilation=dilation,
                    padding=padding,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        n_branch = len(self.dilations) + (1 if self.enable_image_pool else 0)
        # 瓶颈：cat 后 3x3 融合回 channels
        self.bottleneck = ConvModule(
            n_branch * self.channels,
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        self.conv_seg = nn.Conv2d(self.channels, self.num_classes, 1)
        if self.dropout_ratio > 0:
            self.dropout = nn.Dropout2d(self.dropout_ratio)
        else:
            self.dropout = None

    # ---------------- 特征选取 ----------------
    @staticmethod
    def _feat_from_level(mlvl_feats, level):
        """取某层单目 4D 特征(兼容 (B,N,C,H,W) 或 (B,C,H,W))。"""
        x = mlvl_feats[level]
        if x.dim() == 5:
            return x[:, 0]
        return x

    # ---------------- 前向：logits ----------------
    def forward(self, mlvl_feats, img_metas=None):
        """mmseg ASPP 前向：image_pool + 多空洞分支 -> cat -> bottleneck ->
        dropout -> conv_seg。

        返回 dict(seg_preds=Tensor [B,C,H',W'])，H',W'=所选层尺寸。
        """
        x = self._feat_from_level(mlvl_feats, self.in_index)
        aspp_outs = []
        if self.enable_image_pool:
            img = F.interpolate(
                self.image_pool(x),
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=self.align_corners)
            aspp_outs.append(img)
        for aspp_conv in self.aspp_convs:
            aspp_outs.append(aspp_conv(x))
        feats = self.bottleneck(torch.cat(aspp_outs, dim=1))
        seg_preds = self.cls_seg(feats)
        return dict(seg_preds=seg_preds)

    def cls_seg(self, feat):
        """分类：dropout(仅训练) + 1x1 conv -> logits。"""
        if self.dropout is not None and self.training:
            feat = self.dropout(feat)
        return self.conv_seg(feat)

    def _get_preds(self, x, data_samples):
        """兼容：x 为 dict(preds) 或原始多尺度特征。"""
        if isinstance(x, dict):
            return x
        return self.forward(x)

    # ---------------- 训练损失（仅 CE）----------------
    def loss(self, x, data_samples):
        """计算 CE 损失。

        x 兼容 preds dict 或原始多尺度特征(同 RGBSegHead)。
        GT seg_map 为 1/4 尺度；若 logits 尺度与其不一致则 bilinear resize
        到 GT 尺寸(与 mmseg loss_by_feat 一致)。
        """
        preds = self._get_preds(x, data_samples)
        seg_logits = preds['seg_preds']
        gt = torch.stack([ds.gt_seg_map for ds in data_samples]).to(
            seg_logits.device).long()  # [B,H,W]
        if seg_logits.shape[-2:] != gt.shape[-2:]:
            seg_logits = F.interpolate(
                seg_logits,
                size=gt.shape[-2:],
                mode='bilinear',
                align_corners=self.align_corners)
        if isinstance(self.loss_decode, nn.ModuleList):
            loss = sum(l(seg_logits, gt) for l in self.loss_decode)
        else:
            loss = self.loss_decode(seg_logits, gt)
        return dict(loss_seg=loss)

    # ---------------- 推理 ----------------
    def predict(self, x, data_samples, rescale=True):
        """推理：把 seg logits 放大到 GT(或特征)尺度后 argmax，写入
        data_samples.pred_seg_map。

        分类在 stride8 等粗尺度时，logits(H/8) 与 GT(1/4, H/4) 分辨率不一致：
        这里像 loss 一样先 bilinear 放大到 GT 尺寸再 argmax，保证 RGBSegMetric
        与可视化拿到与 GT 对齐的 pred_seg_map（预测语义仍是原粗尺度）。
        """
        preds = self._get_preds(x, data_samples)
        seg_logits = preds['seg_preds']
        # 目标尺度：以本批 data_samples 里 gt_seg_map 尺寸为准（val/test 有 GT）；
        # 无 GT（纯推理）则保持特征原尺度，由上层自行放大。
        gt_sizes = [tuple(ds.gt_seg_map.shape[-2:]) for ds in data_samples
                    if hasattr(ds, 'gt_seg_map')]
        if gt_sizes and seg_logits.shape[-2:] != gt_sizes[0]:
            seg_logits = F.interpolate(
                seg_logits, size=gt_sizes[0], mode='bilinear',
                align_corners=self.align_corners)
        for i, ds in enumerate(data_samples):
            ds.pred_seg_map = seg_logits[i].argmax(0)
        return data_samples
