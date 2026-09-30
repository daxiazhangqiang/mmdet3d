# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------
# FCNHead —— 移植自 mmsegmentation/mmseg/models/decode_heads/fcn_head.py
# (标准 mmseg FCNHead 的算子结构，按 BEVOCC/MultiHeadDetector 接口适配)
#
# 算子级设计(与 mmseg 一致)：
#   输入：mlvl_feats[in_index] 单层特征 [B,C,H,W]（BEVOCC 中取 FPN out0 = stride4）
#   -> num_convs 个 ConvModule(k=kernel_size, pad, 可选 dilation; BN+ReLU)
#   -> 若 concat_input=True: cat(原始输入, convs 输出) -> conv_cat ConvModule
#   -> Dropout2d(dropout_ratio, 仅训练期)   [mmseg cls_seg 语义]
#   -> conv_seg Conv1x1(channels -> num_classes)  -> 逐像素 logits
#
# 对比口径(用户指定)：**标准 mmseg —— 仅 CrossEntropy loss、无 Dice、无 aux**，
# 用于与自研 RGBSegHead(带 top-down ctx_fuse) 的公平对比基线。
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
class FCNHead(BaseModule):
    """Fully Convolutional Networks head (standard mmseg-style, ported).

    Args:
        in_channels (int): 输入特征通道(所选层的)。
        num_classes (int): 类别数。
        in_index (int): 取 mlvl_feats 的哪一层；BEVOCC 主头取 0(stride4)。
        channels (int): 中间通道数。
        num_convs (int): head 内卷积个数(默认 2, mmseg FCN 默认)。
        kernel_size (int): 卷积核(默认 3)。
        concat_input (bool): 是否把输入与 convs 输出拼接后再分类(mmsg FCN 特性)。
        dilation (int): head 内卷积膨胀率(默认 1)。
        dropout_ratio (float): 分类前 Dropout2d 概率(默认 0.1, mmseg 默认)。
        norm_cfg (dict|None): head 内 ConvModule 归一化配置(默认 None=无 BN)。
        act_cfg (dict): 激活配置(默认 ReLU)。
        ignore_index (int): CE 忽略标签(默认 255)。
        align_corners (bool): 上采样 align_corners(默认 False)。
        loss_decode (dict): 仅 CrossEntropy(标准 mmseg 口径)。
        train_cfg / test_cfg: 兼容 MultiHeadDetector 传入(本头不使用)。
    """

    def __init__(self,
                 in_channels=128,
                 channels=128,
                 num_classes=19,
                 in_index=0,
                 num_convs=2,
                 kernel_size=3,
                 concat_input=True,
                 dilation=1,
                 dropout_ratio=0.1,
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
        assert num_convs >= 0 and dilation > 0 and isinstance(dilation, int)
        assert isinstance(in_index, int), \
            f'BEVOCC FCNHead 仅支持单层 in_index(int)，got {in_index}'
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.in_index = in_index
        # 与 RGBSegHead 对齐的判别属性：infer_video_frames.py 用
        # `hasattr(head, 'seg_level')` 区分分割头与 BEVOCC 头。
        self.seg_level = in_index
        self.num_convs = num_convs
        self.concat_input = concat_input
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dropout_ratio = dropout_ratio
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
            # 兼容传 list（一般只用单 CE）
            self.loss_decode = nn.ModuleList(
                [MODELS.build(l) for l in loss_decode])
        else:
            raise TypeError(f'loss_decode 应为 dict 或序列，got {loss_decode}')

        self._init_layers()

    def _init_layers(self):
        conv_padding = (self.kernel_size // 2) * self.dilation
        convs = []
        convs.append(
            ConvModule(
                self.in_channels,
                self.channels,
                kernel_size=self.kernel_size,
                padding=conv_padding,
                dilation=self.dilation,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        for _ in range(self.num_convs - 1):
            convs.append(
                ConvModule(
                    self.channels,
                    self.channels,
                    kernel_size=self.kernel_size,
                    padding=conv_padding,
                    dilation=self.dilation,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        self.convs = nn.Sequential(*convs) if self.num_convs > 0 \
            else nn.Identity()
        if self.concat_input:
            self.conv_cat = ConvModule(
                self.in_channels + self.channels,
                self.channels,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)
        self.conv_seg = nn.Conv2d(self.channels, self.num_classes,
                                  kernel_size=1)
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
        """mmseg FCN 前向：convs -> (可选 concat) -> dropout -> conv_seg。

        返回 dict(seg_preds=Tensor [B,C,H',W'])，H',W'=所选层尺寸。
        """
        x = self._feat_from_level(mlvl_feats, self.in_index)
        feats = self.convs(x)
        if self.concat_input:
            feats = self.conv_cat(torch.cat([x, feats], dim=1))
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
        """推理：argmax 写入 data_samples.pred_seg_map(与 RGBSegHead 一致)。"""
        preds = self._get_preds(x, data_samples)
        seg_preds = preds['seg_preds']
        for i, ds in enumerate(data_samples):
            ds.pred_seg_map = seg_preds[i].argmax(0)
        return data_samples
