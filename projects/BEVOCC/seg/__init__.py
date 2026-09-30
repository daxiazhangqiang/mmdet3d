# ------------------------------------------------------------------------
# BEVOCC/seg：图像语义分割子项目入口
# 注册：数据集 / 变换 / head / detector / 指标。
# 与 BEV OCC 解耦（projects/BEVOCC/seg 只做图像语义分割）。
# ------------------------------------------------------------------------
from .dataset import (ADE20KSegDataset, COCODynamicDataset,
                      ScanNetFramesSegDataset, SUNRGBDSegDataset)
from .detector import RGBSegDetector
from .head import RGBSegHead
from .losses import SegDiceLoss
from .metrics import RGBSegMetric
from .transforms import (ColorJitterSeg, LoadRGBImage, LoadSegAnnotations,
                         PackRGBSegInputs, RandomFlipSeg, RandomGaussianBlur,
                         ResizeSeg)

# ------------------------------------------------------------------------
# 桥接 mmdet 损失到 mmdet3d.MODELS：
#   本机 mmdet3d 的 MODELS 与 mmdet.MODELS 是兄弟而非父子，head 里
#   MODELS.build(loss_...) 可能查不到 mmdet 注册的 CrossEntropyLoss 等。
# ------------------------------------------------------------------------
import mmdet.models.losses  # noqa: F401  确保 mmdet 损失已注册
from mmdet.registry import MODELS as _MMDET_MODELS
from mmdet3d.registry import MODELS as _M3D_MODELS

for _name in ('CrossEntropyLoss', 'FocalLoss', 'L1Loss', 'GIoULoss'):
    if _name in _MMDET_MODELS and _name not in _M3D_MODELS:
        _M3D_MODELS.register_module(module=_MMDET_MODELS.get(_name))

__all__ = [
    'SUNRGBDSegDataset', 'COCODynamicDataset', 'ADE20KSegDataset',
    'ScanNetFramesSegDataset', 'RGBSegDetector', 'RGBSegHead', 'RGBSegMetric',
    'SegDiceLoss', 'LoadRGBImage', 'LoadSegAnnotations', 'ResizeSeg',
    'PackRGBSegInputs', 'RandomFlipSeg', 'ColorJitterSeg', 'RandomGaussianBlur'
]
