# ------------------------------------------------------------------------
# RGBSegDetector：单目图像 -> 图像语义分割
#
# 结构：img_backbone + img_neck + RGBSegHead。
# 纯图像分割任务：不需要 lidar2img / 3D 位置编码。
# 兼容 mmdet3d 1.x 训练/验证/ONNX：
#   - loss    : 前向 -> head.loss
#   - predict : 前向 -> head.predict（argmax 写回 data_samples）
#   - _forward: tensor 模式（ONNX 导出用）
# ------------------------------------------------------------------------
import copy

import torch

from mmdet3d.models.detectors import Base3DDetector
from mmdet3d.registry import MODELS


@MODELS.register_module()
class RGBSegDetector(Base3DDetector):
    """单目图像语义分割检测器。

    Args:
        img_backbone (dict): 图像骨干网配置（mmdet 注册）。
        img_neck (dict): 图像 neck 配置（mmdet 注册）。
        head (dict): RGBSegHead 配置。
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
            # 4D (B, C, H, W)：单目分割，N 恒为 1
            N = 1
            B = img.size(0)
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
