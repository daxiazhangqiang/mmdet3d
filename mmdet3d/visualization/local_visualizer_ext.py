from typing import Dict, List, Optional, Tuple, Union

import cv2
import mmcv
import numpy as np
from mmengine.dist import master_only
from mmdet.structures import DetDataSample
from mmpose.structures import PoseDataSample
from mmengine.logging import print_log
from mmdet.visualization import DetLocalVisualizer, get_palette
from mmpose.visualization import PoseLocalVisualizer
from mmdet3d.registry import VISUALIZERS

@VISUALIZERS.register_module()
class DetLocalVisualizerExt(DetLocalVisualizer):
    def __init__(self, name: str = 'visualizer', **kwargs):
        super().__init__(name=name, **kwargs)

    @master_only
    def add_datasample(
            self,
            name: str,
            image: np.ndarray,
            data_sample: Optional['DetDataSample'] = None,
            draw_gt: bool = True,
            draw_pred: bool = True,
            show: bool = False,
            wait_time: float = 0,
            out_file: Optional[str] = None,
            pred_score_thr: float = 0.3,
            step: int = 0) -> None:
        image = image.clip(0, 255).astype(np.uint8)

        # Resolve dataset-specific classes/palette based on dataset_flag
        origin_meta = self.dataset_meta.get('origin_metainfo', None)
        if origin_meta is not None and data_sample is not None:
            flag = data_sample.dataset_flag
            self.dataset_meta['classes'] = origin_meta[flag].get('classes', None)
            self.dataset_meta['palette'] = origin_meta[flag].get('palette', None)

        super().add_datasample(
            name=name, image=image, data_sample=data_sample,
            draw_gt=draw_gt, draw_pred=draw_pred, show=show,
            wait_time=wait_time, out_file=out_file,
            pred_score_thr=pred_score_thr, step=step)

        
@VISUALIZERS.register_module()
class PoseLocalVisualizerExt(PoseLocalVisualizer):
    def __init__(self, name: str = 'visualizer', **kwargs):
        super().__init__(name=name, **kwargs)

    @master_only
    def add_datasample(
            self,
            name: str,
            image: np.ndarray,
            data_sample: 'PoseDataSample',
            draw_gt: bool = True,
            draw_pred: bool = True,
            draw_heatmap: bool = False,
            draw_bbox: bool = True,
            show_kpt_idx: bool = False,
            skeleton_style: str = 'mmpose',
            show: bool = False,
            wait_time: float = 0,
            out_file: Optional[str] = None,
            kpt_thr: float = 0.3,
            step: int = 0,
            **kwargs) -> None:
        # Resolve dataset-specific metainfo based on dataset_flag
        origin_meta = self.dataset_meta.get('origin_metainfo', None)
        if origin_meta is not None and data_sample is not None:
            flag = data_sample.dataset_flag
            flag_meta = origin_meta[flag]
            for key in flag_meta:
                self.dataset_meta[key] = flag_meta[key]
            # Apply to instance attributes (same pattern as set_dataset_meta)
            self.bbox_color = flag_meta.get('bbox_color', self.bbox_color)
            self.kpt_color = flag_meta.get('keypoint_colors', self.kpt_color)
            self.link_color = flag_meta.get('skeleton_link_colors', self.link_color)
            self.skeleton = flag_meta.get('skeleton_links', self.skeleton)

        super().add_datasample(
            name=name, image=image, data_sample=data_sample,
            draw_gt=draw_gt, draw_pred=draw_pred, draw_heatmap=draw_heatmap,
            draw_bbox=draw_bbox, show_kpt_idx=show_kpt_idx,
            skeleton_style=skeleton_style, show=show, wait_time=wait_time,
            out_file=out_file, kpt_thr=kpt_thr, step=step)