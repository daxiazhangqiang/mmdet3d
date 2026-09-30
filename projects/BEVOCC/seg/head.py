# ------------------------------------------------------------------------
# RGBSegHead：单目图像 -> 图像语义分割（仅此一个任务）
#
# 输入：neck 多尺度特征（stride 4/8/16，单目 N=1）
# 输出：seg_level 特征层（stride 4 -> 原图 1/4）的逐像素类别 logits
#       (B, num_classes, H/4, W/4)
#
# 与 BEV OCC 解耦：无 BEV query / cross-attn / 3D 位置编码，结构简单。
# 损失：交叉熵（ignore_index=255，未标注/填充区忽略）。
# ------------------------------------------------------------------------
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import Conv2d
from mmengine.model import BaseModule

from mmdet3d.registry import MODELS


@MODELS.register_module()
class RGBSegHead(BaseModule):
    """图像语义分割头。

    Args:
        in_channels (int): neck 输出通道数。
        embed_dims (int): 分割分支中间通道数。
        num_classes (int): 训练类别数（不含 ignore）。
        seg_level (int): 使用的特征层索引（stride = 2**(seg_level+4)? 见 neck；
            默认 0 -> stride 4 -> H/4 x W/4）。
        dropout (float): 分割分支分类前的 Dropout2d 概率（默认 0.2，即分割头
            默认启用；显式设 0 可关闭，行为退回旧版）。在主 head/aux head 的
            1x1 分类 conv 前加空间 dropout，抑制分割头对噪声/伪标签的过拟合
            （仅训练期生效，推理/ONNX 自动恒等）。
        loss_seg (dict): 分割损失（mmdet3d.MODELS 构建，默认 CrossEntropy
            ignore_index=255）。
        init_cfg (dict, optional): 初始化配置。
        train_cfg / test_cfg: 兼容 MultiHeadDetector 传入（本头不使用）。
    """

    def __init__(self,
                 in_channels=128,
                 embed_dims=128,
                 num_classes=14,
                 seg_level=0,
                 aux_seg_levels=(),
                 aux_loss_weight=None,
                 use_ctx_fuse=False,
                 ctx_fuse_rank=16,
                 dropout=0.2,   # 默认 0.2：分割头默认启用分类前 Dropout2d 防过拟合
                 loss_seg=dict(
                     type='mmdet.CrossEntropyLoss',
                     ignore_index=255,
                     loss_weight=1.0,
                     avg_non_ignore=True),
                 init_cfg=None,
                 train_cfg=None,
                 test_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.seg_level = seg_level
        self.dropout = float(dropout)
        # loss_seg 支持单个 dict 或 list[dict]（如 CE + Dice），训练时求和
        loss_cfgs = [loss_seg] if isinstance(loss_seg, dict) else list(loss_seg)
        self.loss_seg = nn.ModuleList([MODELS.build(l) for l in loss_cfgs])
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        # route2 深监督：在粗层(stride8/16)各挂一个轻量 head 算 aux loss；
        # 主 head(seg_level，默认 stride4)保留用于推理/导出，aux 仅训练用。
        self.aux_levels = list(aux_seg_levels)
        if aux_loss_weight is None:
            aux_loss_weight = []
        self.aux_weights = [float(w) for w in aux_loss_weight]
        assert len(self.aux_weights) == len(self.aux_levels), \
            f'aux_loss_weight({len(self.aux_weights)}) must match ' \
            f'aux_seg_levels({len(self.aux_levels)})'
        # LoRA 式 coarse→fine 上下文融合开关（仅静态分割头 head0 启用）。
        # use_ctx_fuse=True：s16->s8->s4 低秩融合后喂主头/aux，供静态头独享
        # 全局语境；默认 False 保持与旧行为完全一致。
        self.use_ctx_fuse = use_ctx_fuse
        self.ctx_fuse_rank = ctx_fuse_rank
        self._init_layers()

    def _init_layers(self):
        # 分类块：3x3(BN+ReLU) -> [Dropout2d] -> 1x1 分类 conv。
        # dropout>0 时在分类前加空间 dropout（仅训练期激活），抑制分割头对
        # 噪声/伪标签过拟合；=0 时序列与旧版逐层完全一致。
        def _cls_block():
            layers = [
                nn.Conv2d(self.embed_dims, self.embed_dims, 3, padding=1,
                          bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
            ]
            if self.dropout > 0:
                layers.append(nn.Dropout2d(self.dropout))
            layers.append(nn.Conv2d(self.embed_dims, self.num_classes, 1))
            return nn.Sequential(*layers)

        self.input_proj = Conv2d(self.in_channels, self.embed_dims, 1)
        self.seg_head = _cls_block()
        # 每层 aux = 少量 conv + MLP(1x1)：输入即 FPN 该层通道(=embed_dims)。
        # 因为 FPN 已 top-down 融合：out1(stride8)=s8+↑s16、out0(stride4)=
        # s4+↑s8+↑s16，所以 aux 挂在 out1/out2 天然带有更高层语义。
        self.aux_heads = nn.ModuleList([_cls_block() for _ in self.aux_levels])
        # LoRA 式 coarse→fine 上下文融合（use_ctx_fuse=True 才建参）：
        # 自最粗层(max aux)向 seg_level 每相邻层对挂一个低秩 adapter
        #   conv1x1(C -> r) -> ReLU -> conv1x1(r -> C)
        # 对源(粗)层特征算增量，nearest 2x 上采样后残差(shortcut)加到目标
        # (细)层。融合链: s16 -> s8 -> s4(主)。参数只随静态头 loss 更新，
        # 相当于给静态分割一份"私有的全局语境通路"，避免被 COCO/ScanNet
        # 的迭代把 FPN 里适用于静态分割的信息对冲掉。
        self.ctx_chain = []
        self.ctx_adapters = nn.ModuleDict()
        if self.use_ctx_fuse and self.aux_levels:
            coarse = max(self.aux_levels)
            for src in range(coarse, self.seg_level, -1):
                dst = src - 1
                self.ctx_chain.append((src, dst))
                self.ctx_adapters[f'{src}to{dst}'] = nn.Sequential(
                    nn.Conv2d(self.embed_dims, self.ctx_fuse_rank, 1,
                              bias=False),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(self.ctx_fuse_rank, self.embed_dims, 1))

    @staticmethod
    def _feat_from_level(mlvl_feats, level):
        """取某层的单目 4D 特征（兼容 (B,N,C,H,W) 或 (B,C,H,W)）。"""
        x = mlvl_feats[level]
        if x.dim() == 5:
            return x[:, 0]  # 单目 N=1
        return x

    def _ctx_fused(self, mlvl_feats):
        """LoRA 式 coarse→fine 上下文融合（use_ctx_fuse=True 才生效）。

        按 stride 从粗到细逐层：对每个 (src, dst=src-1) 相邻层对，把 src 的
        （若 src 也已被更粗层融合则用融合后）特征过低秩 adapter 得增量，
        nearest 2x 上采样后残差加到 dst 的原始特征上。
        返回 {level: 融合后特征}；未启用/无特征时返回 {}。
        """
        if not self.use_ctx_fuse or not self.ctx_chain:
            return {}
        fused = {}
        for src, dst in self.ctx_chain:
            src_feat = fused.get(src)
            if src_feat is None:
                src_feat = self._feat_from_level(mlvl_feats, src)
                fused[src] = src_feat
            delta = self.ctx_adapters[f'{src}to{dst}'](src_feat)
            delta = F.interpolate(delta, scale_factor=2, mode='nearest')
            dst_raw = self._feat_from_level(mlvl_feats, dst)
            fused[dst] = dst_raw + delta
        return fused

    def forward(self, mlvl_feats, img_metas=None):
        """前向（主 head，stride=seg_level 默认 4）：多尺度 -> 分割 logits。

        use_ctx_fuse=True 时主 head 输入为 coarse→fine 融合后的 stride4
        特征（s16->s8->s4，LoRA 低秩残差），训练与推理/ONNX 同路；
        关闭时退回原始 stride4，行为与旧版完全一致。
        aux(粗层深监督) 不在 forward 算：predict / ONNX 保持单路 seg_preds；
        aux logits 只在 loss() 里用（融合后）特征计算。

        Args:
            mlvl_feats (list[Tensor]): 多尺度特征，每项 (B, N, C, H, W)。
            img_metas (list[dict], optional): 图像元信息（本任务不使用）。

        Returns:
            dict: seg_preds (Tensor): (B, num_classes, H/4, W/4)。
        """
        fused = self._ctx_fused(mlvl_feats)
        if self.seg_level in fused:
            feat = fused[self.seg_level]
        else:
            feat = self._feat_from_level(mlvl_feats, self.seg_level)
        feat = self.input_proj(feat)
        seg_preds = self.seg_head(feat)  # (B, num_classes, H, W)
        return dict(seg_preds=seg_preds)

    def _get_preds(self, x, data_samples):
        """兼容两种调用方式：
          - x 为 preds dict（RGBSegDetector 直接传 forward 结果）
          - x 为多尺度特征（MultiHeadDetector 直接传 backbone/neck 输出）
        """
        if isinstance(x, dict):
            return x
        img_metas = [copy.deepcopy(ds.metainfo) for ds in data_samples]
        return self.forward(x, img_metas)

    @staticmethod
    def _downsample_gt(gt, size):
        """GT(1/4, 96x160) nearest 降采样到 aux 层分辨率（保留标签语义）。"""
        return F.interpolate(
            gt.unsqueeze(1).float(), size=size,
            mode='nearest').squeeze(1).long()

    def _aux_losses(self, mlvl_feats, gt):
        """route2 深监督：对 aux_seg_levels(stride8/16) 各算一份轻量 aux loss。

        FPN 已 top-down 融合，这里 aux 的 stride8 头(out1)天然带 stride16
        语义、stride4 主头(out0)带全金字塔语义；GT 按各层分辨率 nearest
        降采样后与 aux logits 就地比较。
        """
        losses = dict()
        # use_ctx_fuse=True：aux 改在"融合后"的粗层特征上算，把梯度直接给
        # coarse→fine 融合适配器；否则与原行为一致（用原始 FPN 该层特征）。
        fused = self._ctx_fused(mlvl_feats)
        for i, level in enumerate(self.aux_levels):
            feat = fused.get(level)
            if feat is None:
                feat = self._feat_from_level(mlvl_feats, level)
            aux_pred = self.aux_heads[i](feat)
            gt_l = self._downsample_gt(gt, aux_pred.shape[-2:])
            aux = sum(l(aux_pred, gt_l) for l in self.loss_seg)
            losses[f'loss_aux_s{2 ** (level + 2)}'] = aux * self.aux_weights[i]
        return losses

    def loss(self, x, data_samples):
        """计算分割损失（主 head + 可选粗层 aux 深监督）。

        Args:
            x (dict | list[Tensor]): 若为 dict 则是 forward 输出（含
                seg_preds，无原始多尺度特征，只能算主 loss）；若为多尺度
                特征（MultiHeadDetector 传入）则主/aux 都算。
            data_samples (list[Det3DDataSample]): 含 gt_seg_map (H, W) int64。
        """
        preds = self._get_preds(x, data_samples)
        seg_preds = preds['seg_preds']
        gt = torch.stack([ds.gt_seg_map for ds in data_samples]).to(
            seg_preds.device).long()
        # 主头可能在粗尺度(seg_level=/8 等)上预测，而 GT 是 1/4；此时把主
        # logits bilinear 放大到 GT 尺寸再算主 loss（s4 用法恒等，无开销）。
        if seg_preds.shape[-2:] != gt.shape[-2:]:
            seg_preds = F.interpolate(
                seg_preds, size=gt.shape[-2:], mode='bilinear',
                align_corners=False)
        losses = {'loss_seg': sum(l(seg_preds, gt) for l in self.loss_seg)}
        # aux 深监督需要原始多尺度特征；MultiHeadDetector.loss 传的是 list
        if self.aux_levels and isinstance(x, (list, tuple)):
            losses.update(self._aux_losses(x, gt))
        return losses

    def predict(self, x, data_samples, rescale=True):
        """推理：把主 head logits 放大到 GT(或特征)尺度后 argmax，写入
        data_samples.pred_seg_map。

        主头在粗尺度(如 /8)预测时，logits 与 GT(1/4) 分辨率不一致；这里像
        loss 一样先 bilinear 放大到 GT 尺寸再 argmax，保证 RGBSegMetric 与
        可视化对齐（s4 用法恒等）。无 GT（纯推理）则保持特征原尺度。
        """
        preds = self._get_preds(x, data_samples)
        seg_preds = preds['seg_preds']
        gt_sizes = [tuple(ds.gt_seg_map.shape[-2:]) for ds in data_samples
                    if hasattr(ds, 'gt_seg_map')]
        if gt_sizes and seg_preds.shape[-2:] != gt_sizes[0]:
            seg_preds = F.interpolate(
                seg_preds, size=gt_sizes[0], mode='bilinear',
                align_corners=False)
        for i, ds in enumerate(data_samples):
            ds.pred_seg_map = seg_preds[i].argmax(0)
        return data_samples
