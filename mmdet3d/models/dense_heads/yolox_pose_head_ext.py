from itertools import zip_longest
from typing import List, Optional, Union
from mmpose.models.heads.hybrid_heads import YOLOXPoseHead
from mmengine.logging import print_log
from mmdet3d.registry import MODELS
from mmpose.utils.typing import (ConfigType, InstanceList, OptConfigType,
                                 OptMultiConfig, PixelDataList, SampleList)


@MODELS.register_module()
class YOLOXPoseHeadExt(YOLOXPoseHead):
    def __init__(self, *args, **kwargs):
        self.train_cfg = kwargs.pop('train_cfg', None)
        self.test_cfg = kwargs.pop('test_cfg', None)
        print_log(f"[YOLOXPoseHeadExt]train_cfg={self.train_cfg}," \
                  f"test_cfg={self.test_cfg}", logger='current')
        super().__init__(*args, **kwargs)

    def loss(self,
             feats,
             batch_data_samples,
             train_cfg={}) -> dict:
        if self.train_cfg is not None:
            train_cfg = self.train_cfg
        return super().loss(feats, batch_data_samples, train_cfg=train_cfg)
    
    def predict(self, feats, batch_data_samples, test_cfg={}, **kwargs):
        if self.test_cfg is not None:
            test_cfg = self.test_cfg
        preds = super().predict(feats, batch_data_samples, test_cfg=test_cfg)
        if isinstance(preds, tuple):
            batch_pred_instances, batch_pred_fields = preds
        else:
            batch_pred_instances = preds
            batch_pred_fields = None

        results = self.add_pred_to_datasample(batch_pred_instances,
                                            batch_pred_fields, batch_data_samples)
        return results
    
    def add_pred_to_datasample(self, batch_pred_instances: InstanceList,
                               batch_pred_fields: Optional[PixelDataList],
                               batch_data_samples: SampleList) -> SampleList:
        assert len(batch_pred_instances) == len(batch_data_samples)
        if batch_pred_fields is None:
            batch_pred_fields = []
        results_list = []
        for pred_instances, pred_fields, data_sample in zip_longest(
                batch_pred_instances, batch_pred_fields, batch_data_samples):

            input_size = data_sample.metainfo['input_size']
            input_center = data_sample.metainfo['input_center']
            input_scale = data_sample.metainfo['input_scale']

            # convert keypoint coordinates from input space to image space
            pred_instances.keypoints = pred_instances.keypoints / input_size \
                * input_scale + input_center - 0.5 * input_scale
            if 'keypoints_visible' not in pred_instances:
                pred_instances.keypoints_visible = \
                    pred_instances.keypoint_scores

            # convert bbox coordinates from input space to image space
            if 'bboxes' in pred_instances:
                bboxes = pred_instances.bboxes.reshape(
                    pred_instances.bboxes.shape[0], 2, 2)
                bboxes = bboxes / input_size * input_scale + input_center \
                    - 0.5 * input_scale
                pred_instances.bboxes = bboxes.reshape(bboxes.shape[0], 4)

            results_list.append(pred_instances)

        return results_list
    