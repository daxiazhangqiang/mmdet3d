# ------------------------------------------------------------------------
# BEVOCC 项目入口：注册检测器 / head / transformer / 数据集 / 变换 / 指标。
# 与 projects.PETR 解耦（不 import PETR），只依赖 mmdet/mmcv/mmdet3d 核心。
# ------------------------------------------------------------------------
from .bevocc import BEVOCCDetector
from .bevocc_transformer import BEVOCCTransformer
from .dataset import BEVOCCMonoDataset, BEVOCCScanNetDataset
from .head import BEVOCCHead
from .metrics import BEVOCCMetric
from .transforms import (LoadBEVOCCAnnotations, LoadBEVOCCImage,
                         PackBEVOCCInputs, ResizeBEVOCC)

# ------------------------------------------------------------------------
# 桥接 mmdet 损失到 mmdet3d.MODELS：
#   本机 mmdet3d 的 MODELS 与 mmdet.MODELS 是兄弟而非父子，head 里
#   MODELS.build(loss_...) 可能查不到 mmdet 注册的 CrossEntropyLoss 等。
#   这里把常用分割损失一并注册进 mmdet3d.MODELS，保证跨框架可解析。
# ------------------------------------------------------------------------
import mmdet.models.losses  # noqa: F401  确保 mmdet 损失已注册
from mmdet.registry import MODELS as _MMDET_MODELS
from mmdet3d.registry import MODELS as _M3D_MODELS

for _name in ('CrossEntropyLoss', 'FocalLoss', 'L1Loss', 'GIoULoss'):
    if _name in _MMDET_MODELS and _name not in _M3D_MODELS:
        _M3D_MODELS.register_module(module=_MMDET_MODELS.get(_name))

__all__ = [
    'BEVOCCDetector', 'BEVOCCHead', 'BEVOCCTransformer', 'BEVOCCMonoDataset',
    'BEVOCCScanNetDataset', 'LoadBEVOCCImage', 'ResizeBEVOCC',
    'LoadBEVOCCAnnotations', 'PackBEVOCCInputs', 'BEVOCCMetric'
]
