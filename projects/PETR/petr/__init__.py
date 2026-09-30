from .cp_fpn import CPFPN
from .datasets import (CustomNuScenesDataset, MultiCustomNuScenesDataset)
from .hungarian_assigner_3d import HungarianAssigner3D
from .lane_seg_metric import LaneSegMetric
from .match_cost import BBox3DL1Cost
from .nms_free_coder import NMSFreeCoder
from .petr import PETR
from .petr3d_seg import Petr3D_seg
from .petr_head import PETRHead
from .petr_head_seg import PETRHead_seg
from .petr_transformer import (PETRDNTransformer, PETRMultiheadAttention,
                               PETRTransformer, PETRTransformerDecoder,
                               PETRTransformerDecoderLayer,
                               PETRTransformerEncoder)
from .positional_encoding import (LearnedPositionalEncoding3D,
                                  SinePositionalEncoding3D)
from .transforms_3d import GlobalRotScaleTransImage, ResizeCropFlipImage
from .transforms_loading import (LoadMapsFromFiles,
                                 LoadMapsFromFiles_flattenf200f3,
                                 LoadMultiViewImageFromMultiSweepsFiles,
                                 Pack3DDetInputs_lane)
from .transforms_mv import (NormalizeMultiviewImage, PadMultiViewImage,
                            PhotoMetricDistortionMultiViewImage)
from .utils import denormalize_bbox, normalize_bbox
from .vovnetcp import VoVNetCP

# ------------------------------------------------------------------------
# 桥接 mmdet 损失到 mmdet3d.MODELS：
#   本机 mmdet3d 的 MODELS parent=mmengine（与 mmdet.MODELS 是兄弟而非父子），
#   导致 PETRHead（继承 mmdet.AnchorFreeHead）在构建 loss_cls 时查不到
#   mmdet 注册的 FocalLoss/L1Loss/GIoULoss 等。这里把 mmdet 常用损失
#   一并注册进 mmdet3d.MODELS，保证跨框架可解析。
# ------------------------------------------------------------------------
import mmdet.models.losses  # noqa: F401  确保 mmdet 损失已注册
from mmdet.registry import MODELS as _MMDET_MODELS
from mmdet3d.registry import MODELS as _M3D_MODELS

for _name in ('FocalLoss', 'L1Loss', 'GIoULoss', 'CrossEntropyLoss',
              'SmoothL1Loss', 'SmoothL1Loss'):
    if _name in _MMDET_MODELS and _name not in _M3D_MODELS:
        _M3D_MODELS.register_module(module=_MMDET_MODELS.get(_name))

__all__ = [
    'GlobalRotScaleTransImage', 'ResizeCropFlipImage', 'VoVNetCP', 'PETRHead',
    'PETRHead_seg', 'Petr3D_seg', 'CPFPN', 'HungarianAssigner3D',
    'NMSFreeCoder', 'BBox3DL1Cost', 'LearnedPositionalEncoding3D',
    'PETRDNTransformer', 'PETRMultiheadAttention', 'PETRTransformer',
    'PETRTransformerDecoder', 'PETRTransformerDecoderLayer',
    'PETRTransformerEncoder', 'PETR', 'SinePositionalEncoding3D',
    'denormalize_bbox', 'normalize_bbox', 'CustomNuScenesDataset',
    'MultiCustomNuScenesDataset', 'LoadMapsFromFiles',
    'LoadMapsFromFiles_flattenf200f3', 'LoadMultiViewImageFromMultiSweepsFiles',
    'Pack3DDetInputs_lane', 'LaneSegMetric',
    'NormalizeMultiviewImage', 'PadMultiViewImage',
    'PhotoMetricDistortionMultiViewImage'
]
