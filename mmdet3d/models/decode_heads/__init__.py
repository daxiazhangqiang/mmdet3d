# Copyright (c) OpenMMLab. All rights reserved.
from .aspp_head import ASPPHead
from .cylinder3d_head import Cylinder3DHead
from .decode_head import Base3DDecodeHead
from .dgcnn_head import DGCNNHead
from .fcn_head import FCNHead
from .minkunet_head import MinkUNetHead
from .paconv_head import PAConvHead
from .pointnet2_head import PointNet2Head

__all__ = [
    'PointNet2Head', 'DGCNNHead', 'PAConvHead', 'Cylinder3DHead',
    'Base3DDecodeHead', 'MinkUNetHead', 'FCNHead', 'ASPPHead'
]
