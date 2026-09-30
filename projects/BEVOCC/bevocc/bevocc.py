# ------------------------------------------------------------------------
# BEVOCC 检测器（单目图像 -> 双任务：图像语义分割 + BEV 2D OCC）
#
# 结构：img_backbone + img_neck + BEVOCCHead。
# 兼容 mmdet3d 1.x 训练/验证/ONNX(tensor 模式)：
#   - loss    : 前向 -> head.loss
#   - predict : 前向 -> head.predict（argmax 写回 data_samples）
#   - _forward: tensor 模式（ONNX 导出用）
# add_lidar2img 在本文件内实现（计算 lidar->img 投影矩阵），供 3D 位置编码使用。
# ------------------------------------------------------------------------
import copy

import torch

from mmdet3d.models.detectors import Base3DDetector
from mmdet3d.registry import MODELS


@MODELS.register_module()
class BEVOCCDetector(Base3DDetector):
    """BEVOCC 单目双任务检测器。

    Args:
        img_backbone (dict): 图像骨干网配置（mmdet 注册）。
        img_neck (dict): 图像 neck 配置（mmdet 注册）。
        head (dict): BEVOCCHead 配置。
        data_preprocessor (dict): Det3DDataPreprocessor 配置。
        init_cfg (dict, optional): 初始化配置。
    """

    def __init__(self,
                 img_backbone,
                 img_neck,
                 head,
                 data_preprocessor=None,
                 init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = MODELS.build(img_backbone)
        self.neck = MODELS.build(img_neck)
        self.head = MODELS.build(head)

    def extract_feat(self, img, img_metas):
        """backbone + neck，输出多尺度 (B, N, C, H, W) 特征。"""
        if isinstance(img, list):
            img = torch.stack(img, 0)
        if img.dim() == 5:
            B, N, C, H, W = img.size()
            img = img.view(B * N, C, H, W)
        else:
            # 4D (B, C, H, W)：单目，按 metas 推断相机数 N
            N = len(img_metas[0]['lidar2img']) if (
                img_metas and 'lidar2img' in img_metas[0]) else 1
            B = img.size(0) // N
        img_feats = self.backbone(img)
        if self.with_neck:
            img_feats = self.neck(img_feats)
        reshaped = []
        for f in img_feats:
            BN, C, H, W = f.size()
            reshaped.append(f.view(B, int(BN / B), C, H, W))
        return reshaped

    def _get_img_and_metas(self, inputs, data_samples):
        img = inputs['img'] if 'img' in inputs else inputs['imgs']
        batch_img_metas = [copy.deepcopy(ds.metainfo) for ds in data_samples]
        batch_img_metas = self.add_lidar2img(img, batch_img_metas)
        return img, batch_img_metas

    def loss(self, inputs=None, data_samples=None, mode=None, **kwargs):
        img, batch_img_metas = self._get_img_and_metas(inputs, data_samples)
        img_feats = self.extract_feat(img, batch_img_metas)
        preds = self.head(img_feats, batch_img_metas)
        return self.head.loss(preds, data_samples)

    def predict(self, inputs=None, data_samples=None, mode=None, **kwargs):
        img, batch_img_metas = self._get_img_and_metas(inputs, data_samples)
        img_feats = self.extract_feat(img, batch_img_metas)
        preds = self.head(img_feats, batch_img_metas)
        return self.head.predict(preds, data_samples)

    def _forward(self, inputs=None, data_samples=None, **kwargs):
        """tensor 模式（ONNX 导出）：返回 head 原始输出 dict。"""
        img, batch_img_metas = self._get_img_and_metas(inputs, data_samples)
        img_feats = self.extract_feat(img, batch_img_metas)
        return self.head(img_feats, batch_img_metas)

    def add_lidar2img(self, img, batch_input_metas):
        """计算 'lidar2img' 变换矩阵并写入 metas。

        cam2img = K（3x3 内参），lidar2cam = [R|t]（4x4 外参，lidar->cam）。
        lidar2img = viewpad(K) @ lidar2cam。
        同时把 img_shape 规整为逐相机 (H, W) 列表。
        """
        for meta in batch_input_metas:
            lidar2img_rts = []
            for i in range(len(meta['cam2img'])):
                lidar2cam_rt = torch.tensor(meta['lidar2cam'][i]).double()
                intrinsic = torch.tensor(meta['cam2img'][i]).double()
                viewpad = torch.eye(4).double()
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt)
                lidar2img_rts.append(lidar2img_rt)
            meta['lidar2img'] = lidar2img_rts
            img_shape = meta['img_shape']
            if (isinstance(img_shape, (list, tuple)) and len(img_shape) > 0
                    and isinstance(img_shape[0], (list, tuple))):
                meta['img_shape'] = [tuple(s[:2]) for s in img_shape]
            else:
                meta['img_shape'] = [tuple(img_shape[:2])] * len(
                    meta['cam2img'])
        return batch_input_metas
