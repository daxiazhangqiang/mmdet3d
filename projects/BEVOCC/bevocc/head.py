# ------------------------------------------------------------------------
# BEVOCC Head：单目图像 → 两个输出
#   1) 图像语义分割（Image Segmentation）：分辨率 = 原图 1/4（H/4 x W/4）
#   2) BEV 2D OCC（多分类）：BEV 网格 64x64（可配置），BEV query + cross-attn
#
# 与 PETR 解耦：不 import projects.PETR；PETR 式的 LID 3D 位置编码在
# 本文件内独立实现（position_embeding），供 cross-attn 的 key 使用。
# ------------------------------------------------------------------------
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Conv2d
from mmdet.models.layers.transformer import inverse_sigmoid
from mmengine.model import BaseModule

from mmdet3d.registry import MODELS

from .positional_encoding import pos2posemb2d


@MODELS.register_module()
class BEVOCCHead(BaseModule):
    """BEV 2D OCC 头（单任务）。

    Args:
        in_channels (int): neck 输出通道数。
        embed_dims (int): 模型嵌入维度。
        num_bev_occ_classes (int): BEV 2D OCC 类别数。
        bev_h / bev_w (int): BEV query 网格尺寸，默认 64x64。
        bev_out_h / bev_out_w (int): BEV 输出尺寸，默认=query 尺寸；
            瘦身时 query 用 32x32、输出仍 64x64（decoder 后上采样）。
        bev_level (int): BEV 分支（cross-attn key）使用的特征层级。
        with_position (bool): 是否使用 LID 3D 位置编码作为 key 位置。
        use_key_mask (bool): 是否使用 key_padding_mask（PETR 几何先验）。
            True=屏蔽"射线落在 position_range 盒外"的格子 + pad 区（默认，稳）；
            False=完全不用 mask（方案 B）：去掉"关注中心/忽略边缘"的人工先验，
            交由网络从 GT unknown 自行学习视锥外区域。
        LID / depth_num / depth_start / position_range: 3D 位置编码参数。
        transformer (dict): BEVOCCTransformer 配置。
        loss_bev_occ (dict): BEV OCC 损失（mmdet3d.MODELS 构建）。
        train_cfg / test_cfg: 兼容 MultiHeadDetector 传入（本头不使用）。
    """

    def __init__(self,
                 in_channels=128,
                 embed_dims=128,
                 num_bev_occ_classes=10,
                 bev_h=64,
                 bev_w=64,
                 bev_out_h=None,
                 bev_out_w=None,
                 bev_level=1,
                 with_position=True,
                 use_key_mask=True,
                 LID=True,
                 depth_num=64,
                 depth_start=1,
                 position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
                 transformer=None,
                 loss_bev_occ=dict(
                     type='mmdet.CrossEntropyLoss',
                     ignore_index=255,
                     loss_weight=1.0),
                 init_cfg=None,
                 train_cfg=None,
                 test_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.embed_dims = embed_dims
        self.num_bev_occ_classes = num_bev_occ_classes
        self.bev_h = bev_h
        self.bev_w = bev_w
        # 输出尺寸：默认与 query 网格一致；瘦身时 query=32x32、输出仍 64x64（decoder 后上采样）
        self.bev_out_h = bev_h if bev_out_h is None else bev_out_h
        self.bev_out_w = bev_w if bev_out_w is None else bev_out_w
        self.bev_level = bev_level
        self.with_position = with_position
        self.use_key_mask = use_key_mask
        self.LID = LID
        self.depth_num = depth_num
        self.depth_start = depth_start
        self.position_range = position_range
        self.position_dim = 3 * depth_num
        self.loss_bev_occ = MODELS.build(loss_bev_occ)
        assert transformer is not None, 'BEVOCCHead needs a transformer config'
        self.transformer = MODELS.build(transformer)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self._init_layers()

    # ------------------------------------------------------------------
    # 从 data_samples 提取 head 需要的 img_metas，并补齐 pad_shape / 列表化
    # img_shape / lidar2img（与 BEVOCCDetector.add_lidar2img 逻辑一致）。
    # ------------------------------------------------------------------
    def _get_img_metas(self, data_samples):
        img_metas = [copy.deepcopy(ds.metainfo) for ds in data_samples]
        for meta in img_metas:
            # img_shape 规整为逐相机 (H, W) 列表
            if 'img_shape' in meta:
                img_shape = meta['img_shape']
                if (isinstance(img_shape, (list, tuple)) and len(img_shape) > 0
                        and isinstance(img_shape[0], (list, tuple))):
                    meta['img_shape'] = [tuple(s[:2]) for s in img_shape]
                else:
                    n_cam = len(meta.get('cam2img', [1]))
                    meta['img_shape'] = [tuple(img_shape[:2])] * n_cam
            # pad_shape 缺失时默认等于 img_shape（本任务 640x384 无需 pad）
            if 'pad_shape' not in meta and 'img_shape' in meta:
                meta['pad_shape'] = tuple(meta['img_shape'][0][:2])
            # 计算 lidar2img = viewpad(cam2img) @ lidar2cam
            if ('lidar2img' not in meta and 'cam2img' in meta
                    and 'lidar2cam' in meta):
                lidar2img_rts = []
                for i in range(len(meta['cam2img'])):
                    lidar2cam_rt = torch.tensor(meta['lidar2cam'][i]).double()
                    intrinsic = torch.tensor(meta['cam2img'][i]).double()
                    viewpad = torch.eye(4).double()
                    viewpad[:intrinsic.shape[0],
                            :intrinsic.shape[1]] = intrinsic
                    lidar2img_rt = (viewpad @ lidar2cam_rt)
                    lidar2img_rts.append(lidar2img_rt)
                meta['lidar2img'] = lidar2img_rts
        return img_metas

    def _get_preds(self, x, data_samples):
        """兼容两种调用方式：
          - x 为 preds dict（BEVOCCDetector 直接传 forward 结果）
          - x 为多尺度特征（MultiHeadDetector 直接传 backbone/neck 输出）
        """
        if isinstance(x, dict):
            return x
        img_metas = self._get_img_metas(data_samples)
        return self.forward(x, img_metas)

    def _init_layers(self):
        self.input_proj = Conv2d(self.in_channels, self.embed_dims, 1)

        # ---- BEV 2D OCC ----
        # BEV query：可学习内容 + 固定网格正弦位置
        self.bev_query = nn.Embedding(self.bev_h * self.bev_w, self.embed_dims)
        nx, ny = self.bev_w, self.bev_h
        x = (torch.arange(nx) + 0.5) / nx
        y = (torch.arange(ny) + 0.5) / ny
        grid = torch.stack(torch.meshgrid(x, y, indexing='xy'),
                           -1).reshape(-1, 2)  # (HW, 2) = (x, y)
        self.register_buffer(
            'bev_pos',
            pos2posemb2d(grid, num_pos_feats=self.embed_dims // 2),
            persistent=False)

        if self.with_position:
            self.position_encoder = nn.Sequential(
                nn.Conv2d(self.position_dim, self.embed_dims * 4,
                          kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.embed_dims * 4, self.embed_dims,
                          kernel_size=1, stride=1, padding=0),
            )

        # BEV OCC 解码器：把 (B, C, 64, 64) query 解码为 (B, num_cls, 64, 64)
        self.bev_occ_decoder = nn.Sequential(
            nn.Conv2d(self.embed_dims, self.embed_dims, 3, padding=1,
                      bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embed_dims, self.num_bev_occ_classes, 1),
        )

    # ------------------------------------------------------------------
    # PETR 式 LID 3D 位置编码（独立实现）：把每个图像特征点的
    # 2D 像素沿射线按深度网格反投影到 LiDAR 系 -> 归一化 -> 编码。
    # ------------------------------------------------------------------
    def position_embeding(self, mlvl_feats, img_metas, masks=None):
        eps = 1e-5
        pad_h, pad_w = img_metas[0]['pad_shape']
        # 位置编码的像素坐标范围用 img_shape（真实图像内容尺寸）替代 pad_shape，
        # 使坐标与保比缩放(keep_ratio=True)后的实际内容对齐；pad 区格子由
        # forward 传入的 masks 屏蔽（见 coords_mask 合并）。
        img_shape = img_metas[0].get('img_shape')
        if img_shape is not None:
            img_h, img_w = tuple(img_shape[0][:2])
        else:
            img_h, img_w = pad_h, pad_w
        x_bev = mlvl_feats[self.bev_level]
        if x_bev.dim() == 4:
            # MultiHeadDetector 单目 4D -> N=1
            B, C, H, W = x_bev.shape
            N = 1
        else:
            B, N, C, H, W = x_bev.shape
        coords_h = torch.arange(
            H, device=mlvl_feats[0].device).float() * img_h / H
        coords_w = torch.arange(
            W, device=mlvl_feats[0].device).float() * img_w / W

        if self.LID:
            index = torch.arange(
                start=0, end=self.depth_num, step=1,
                device=mlvl_feats[0].device).float()
            index_1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (
                self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index_1
        else:
            index = torch.arange(
                start=0, end=self.depth_num, step=1,
                device=mlvl_feats[0].device).float()
            bin_size = (self.position_range[3] -
                        self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index

        D = coords_d.shape[0]
        coords = torch.stack(
            torch.meshgrid([coords_w, coords_h, coords_d],
                           indexing='ij')).permute(1, 2, 3, 0)  # W,H,D,3
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)
        coords[..., :2] = coords[..., :2] * torch.maximum(
            coords[..., 2:3], torch.ones_like(coords[..., 2:3]) * eps)

        # img2lidar（= inv(lidar2img)，图像齐次射线点 -> BEV/ego(voxel) 系）
        # 有两种来源：
        #   1) 常规训练/推理：img_metas 带 'lidar2img'（list[4x4]），在
        #      Python 里 numpy 取逆，再 new_tensor 变成图内常量；
        #   2) 动态相机标定导出（ONNX）：wrapper 直接传入已取逆的
        #      'img2lidar' (B, N, 4, 4) 图内输入张量，这里**不再取逆**，
        #      避免在 ONNX/RKNN 图里引入 Inverse 算子（对标定不友好，
        #      精度也更受控于宿主端）。
        img2lidar_t = img_metas[0].get('img2lidar')
        if torch.is_tensor(img2lidar_t):
            img2lidars = img2lidar_t
            if img2lidars.dtype != coords.dtype:
                img2lidars = img2lidars.to(coords.dtype)
        else:
            img2lidars = []
            for img_meta in img_metas:
                img2lidar = [
                    np.linalg.inv(img_meta['lidar2img'][i])
                    for i in range(len(img_meta['lidar2img']))
                ]
                img2lidars.append(np.asarray(img2lidar))
            img2lidars = np.asarray(img2lidars)
            img2lidars = coords.new_tensor(img2lidars)  # (B, N, 4, 4)

        coords = coords.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
        img2lidars = img2lidars.view(B, N, 1, 1, 1, 4,
                                     4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(img2lidars, coords)[..., :3, 0]
        coords3d[..., 0:1] = (coords3d[..., 0:1] - self.position_range[0]) / (
            self.position_range[3] - self.position_range[0])
        coords3d[..., 1:2] = (coords3d[..., 1:2] - self.position_range[1]) / (
            self.position_range[4] - self.position_range[1])
        coords3d[..., 2:3] = (coords3d[..., 2:3] - self.position_range[2]) / (
            self.position_range[5] - self.position_range[2])

        coords_mask = (coords3d > 1.0) | (coords3d < 0.0)
        coords_mask = coords_mask.flatten(-2).sum(-1) > (D * 0.5)
        if masks is not None:
            coords_mask = masks | coords_mask.permute(0, 1, 3, 2)
        coords3d = coords3d.permute(0, 1, 4, 5, 3,
                                    2).contiguous().view(B * N, -1, H, W)
        coords3d = inverse_sigmoid(coords3d)
        coords_position_embeding = self.position_encoder(coords3d)

        return coords_position_embeding.view(B, N, self.embed_dims, H,
                                             W), coords_mask

    def forward(self, mlvl_feats, img_metas):
        """前向：单目多尺度特征 -> 图像分割 + BEV OCC 预测。

        Args:
            mlvl_feats (list[Tensor]): 多尺度特征，每项 (B, N, C, H, W) 或
                (B, C, H, W)（MultiHeadDetector 单目时为 4D，N 推断为 1）。
            img_metas (list[dict]): 含 pad_shape / img_shape / lidar2img。

        Returns:
            dict: bev_occ_preds (Tensor): (B, num_bev_occ_classes, bev_h, bev_w)。
        """
        x_bev = mlvl_feats[self.bev_level]
        if x_bev.dim() == 4:
            # MultiHeadDetector 单目 4D -> (B, 1, C, H, W)
            B, C, H, W = x_bev.shape
            N = 1
            x_bev = x_bev.view(B, N, C, H, W)
        B, N, C, H, W = x_bev.shape

        # padding mask
        input_img_h, input_img_w = img_metas[0]['pad_shape']
        masks = x_bev.new_ones((B, N, input_img_h, input_img_w))
        for img_id in range(B):
            for cam_id in range(N):
                img_h, img_w = img_metas[img_id]['img_shape'][cam_id]
                masks[img_id, cam_id, :img_h, :img_w] = 0
        masks = F.interpolate(masks, size=x_bev.shape[-2:]).to(torch.bool)

        x = self.input_proj(x_bev.flatten(0, 1))
        x = x.view(B, N, self.embed_dims, H, W)

        if self.with_position:
            coords_position_embeding, key_mask = self.position_embeding(
                mlvl_feats, img_metas, masks)
            pos_embed = coords_position_embeding
        else:
            pos_embed = torch.zeros_like(x)
            key_mask = masks

        # key = 图像特征 + 3D 位置编码 -> [HW, B*N, C]
        keys = (x + pos_embed).view(B * N, self.embed_dims,
                                    H * W).permute(2, 0, 1)
        # key_padding_mask：use_key_mask=True（默认）用 PETR 几何 mask（屏蔽
        # 射线落在 position_range 盒外的格子 + pad 区）；use_key_mask=False
        # （方案 B）完全不用 mask——去掉"关注中心/忽略边缘"的人工先验，交由
        # 网络从 GT unknown 自行学习视锥外区域。推理时也省掉 softmax 里 mask
        # 的 -inf 注入（注意力矩阵规模不变，计算量不增反略降）。
        key_padding_mask = None
        if self.use_key_mask and key_mask is not None:
            key_padding_mask = key_mask.reshape(B * N, H * W)
            # 防御：若某条 key_padding_mask 全 True（例如该帧相机视锥完全落在
            # position_range 盒子外，所有图像格子都被 coords_mask 屏蔽），
            # MultiheadAttention 的 softmax 会对全 -inf 求 0/0 -> NaN，
            # 一旦进入 loss 反向就会污染全部权重。这里至少保留一个 key。
            all_masked = key_padding_mask.all(dim=-1, keepdim=True)
            first_col = torch.zeros_like(key_padding_mask)
            first_col[..., 0] = True
            key_padding_mask = key_padding_mask & ~(all_masked & first_col)

        # BEV query = 可学习内容 + 固定网格位置 -> [HW_bev, B, C]
        query = (self.bev_query.weight +
                 self.bev_pos).unsqueeze(1).expand(-1, B, -1)

        out = self.transformer(query, keys, keys, query_pos=None,
                               key_pos=None,
                               key_padding_mask=key_padding_mask)
        out = out.permute(1, 2, 0).view(B, self.embed_dims, self.bev_h,
                                        self.bev_w)
        bev_occ_preds = self.bev_occ_decoder(out)  # (B, num_bev_occ, bev_h, bev_w)
        # 瘦身：query 在较粗网格(如 32x32)上做，输出上采样回目标尺寸(如 64x64)
        if (self.bev_out_h, self.bev_out_w) != (self.bev_h, self.bev_w):
            bev_occ_preds = F.interpolate(
                bev_occ_preds,
                size=(self.bev_out_h, self.bev_out_w),
                mode='bilinear',
                align_corners=False)

        return dict(bev_occ_preds=bev_occ_preds)

    def loss(self, x, data_samples):
        """计算 BEV OCC 损失。

        x 兼容 preds dict 或原始多尺度特征（同 _get_preds 说明）。
        data_samples 需含（由 PackBEVOCCInputs 装入）：
            - bev_occ (Tensor): (bev_h, bev_w) int64 类别图
        """
        preds = self._get_preds(x, data_samples)
        bev_occ_preds = preds['bev_occ_preds']
        gt_bev_occ = torch.stack(
            [ds.bev_occ for ds in data_samples]).to(
                bev_occ_preds.device).long()
        loss_bev_occ = self.loss_bev_occ(bev_occ_preds, gt_bev_occ)
        return dict(loss_bev_occ=loss_bev_occ)

    def predict(self, x, data_samples, rescale=True):
        """推理：argmax 写入 data_samples.pred_bev_occ。

        x 兼容 preds dict 或原始多尺度特征（同 loss）。
        """
        preds = self._get_preds(x, data_samples)
        bev_occ_preds = preds['bev_occ_preds']
        for i, ds in enumerate(data_samples):
            ds.pred_bev_occ = bev_occ_preds[i].argmax(0)
        return data_samples
