# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

import torch
from torch import Tensor
from torch import nn
# registry to mmengine 
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.models import BaseDetector
from mmdet.registry import MODELS
from mmengine.logging import print_log
from mmengine.structures import InstanceData


@MODELS.register_module()
class MultiHeadDetector(BaseDetector):
    """class for multi-task model with struture like below:
        backbone + neck + [head_0, head_1, head_2,...]
    difference between 'MultiHeadDetector' and Single-stage detectors in mmdet
    is that it supports multi-head training. In that case, each iter
    can only train part of the network.
    """

    def __init__(self,
                 backbone: OptConfigType = None,
                 neck: OptConfigType = None,
                 bbox_head: OptMultiConfig = None,
                 train_cfg: OptMultiConfig = None,
                 test_cfg: OptMultiConfig = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 dataset_head_map: OptMultiConfig=None,
                 head_loss_weight = None) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)
        # build all heads
        if not bbox_head:
            raise RuntimeError(f"bbox_head should be config as list of dict")
        self.bbox_heads = nn.ModuleList()
        for idx, s_head in enumerate(bbox_head):
            s_head.update(train_cfg=train_cfg[idx] if train_cfg else None)
            s_head.update(test_cfg=test_cfg[idx] if test_cfg else None)
            self.bbox_heads.append(MODELS.build(s_head))
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        # for multi task
        # dataset_head_map indicates which head will be trained
        if dataset_head_map is not None:
            self.dataset_head_map = dataset_head_map
        else:
            self.dataset_head_map = [[i] for i in range(len(self.bbox_heads))]
        if head_loss_weight is None:
            head_loss_weight = [1.0] * len(self.bbox_heads)
        elif isinstance(head_loss_weight, (int, float)):
            head_loss_weight = [float(head_loss_weight)]
        # ensure all values are float for safe multiplication with tensor
        head_loss_weight = [float(w) for w in head_loss_weight]
        assert len(head_loss_weight) == len(self.bbox_heads), \
            f'head_loss_weight length ({len(head_loss_weight)}) must equal ' \
            f'bbox_heads length ({len(self.bbox_heads)})'
        self.head_loss_weight = head_loss_weight

    def _load_from_state_dict(self, state_dict: dict, prefix: str,
                              local_metadata: dict, strict: bool,
                              missing_keys: Union[List[str], str],
                              unexpected_keys: Union[List[str], str],
                              error_msgs: Union[List[str], str]) -> None:
        """Exchange bbox_head key to rpn_head key when loading two-stage
        weights into single-stage model."""
        bbox_head_prefix = prefix + '.bbox_head' if prefix else 'bbox_head'
        bbox_head_keys = [
            k for k in state_dict.keys() if k.startswith(bbox_head_prefix)
        ]
        rpn_head_prefix = prefix + '.rpn_head' if prefix else 'rpn_head'
        rpn_head_keys = [
            k for k in state_dict.keys() if k.startswith(rpn_head_prefix)
        ]
        if len(bbox_head_keys) == 0 and len(rpn_head_keys) != 0:
            for rpn_head_key in rpn_head_keys:
                bbox_head_key = bbox_head_prefix + \
                                rpn_head_key[len(rpn_head_prefix):]
                state_dict[bbox_head_key] = state_dict.pop(rpn_head_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                      strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        x = self.extract_feat(batch_inputs)
        head_idx_list = self.dataset_head_map[batch_data_samples[0].dataset_flag]
        losses = dict()
        for i, head in enumerate(self.bbox_heads):
            if i in head_idx_list:
                s_head_loss = head.loss(x, batch_data_samples)
                for k, v in s_head_loss.items():
                    losses[k + f'_head_{i}'] = v * self.head_loss_weight[i]
            else:
                # Create a zero dummy loss on unused heads to avoid
                # find_unused_parameters=True in DDP training
                dummy = 0.0
                for p in head.parameters():
                    dummy = dummy + p.sum()
                losses[f'loss_unused_head_{i}'] = dummy * 0.0
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x = self.extract_feat(batch_inputs)

        head_idx = self.dataset_head_map[batch_data_samples[0].dataset_flag][0]
        assert isinstance(head_idx, int), f"infenence must be assigned to single head"
        # print(f"[multi_head_detector]Predict head_idx = {head_idx}")

        if head_idx == 255:
            raise RuntimeError("not implemented")
        results_list = self.bbox_heads[head_idx].predict(
            x, batch_data_samples, rescale=rescale)
        # seg/bevocc 类 head 的 predict 直接把预测写进 data_samples 并原样返回；
        # 检测类 head 返回 list[InstanceData]，需要 add_pred_to_datasample 回写。
        if (isinstance(results_list, (list, tuple)) and len(results_list) > 0
                and not isinstance(results_list[0], InstanceData)):
            return results_list
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> list:
        """Network forward process. Returns raw tensor outputs from all heads.

        Used for ONNX export and inference. Each head's nested output structure
        is preserved in a flat list: [head_0_outputs, head_1_outputs, ...].

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            list: Raw outputs from all bbox_heads, one entry per head.
                  Each entry may be a Tensor or nested tuple/list of Tensors.
        """
        x = self.extract_feat(batch_inputs)
        results = []
        for head in self.bbox_heads:
            results.append(head(x))
        return results

    def extract_feat(self, batch_inputs) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        # auto adpat to 2D and 3D
        if isinstance(batch_inputs, dict) and 'imgs' in batch_inputs:
            batch_imgs = batch_inputs['imgs']
        else:
            batch_imgs = batch_inputs
        x = self.backbone(batch_imgs)
        if self.with_neck:
            x = self.neck(x)
        return x


def _flatten_tensors(outputs):
    """Recursively flatten nested tuples/lists to extract all Tensors.

    Supports arbitrary nesting like:
        - Tensor
        - Tuple[Tensor, ...]
        - List[Tensor, ...]
        - Tuple[List[Tensor], Tensor, ...]
    """
    if isinstance(outputs, Tensor):
        return [outputs]
    elif isinstance(outputs, (list, tuple)):
        result = []
        for item in outputs:
            result.extend(_flatten_tensors(item))
        return result
    else:
        return []


@MODELS.register_module()
class MultiHeadDetectorBN(MultiHeadDetector):
    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Unlike the parent class, inactive heads still run their forward pass
        (head(x)) so that BN running_mean / running_var are updated with all
        data distributions.  The output tensors of inactive heads are summed
        and multiplied by zero, producing a single zero dummy loss that keeps
        DDP happy without find_unused_parameters=True.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples.

        Returns:
            dict: A dictionary of loss components.
        """
        x = self.extract_feat(batch_inputs)
        head_idx_list = self.dataset_head_map[batch_data_samples[0].dataset_flag]
        losses = dict()
        unused_dummy = 0.0
        for i, head in enumerate(self.bbox_heads):
            if i in head_idx_list:
                s_head_loss = head.loss(x, batch_data_samples)
                for k, v in s_head_loss.items():
                    losses[k + f'_head_{i}'] = v * self.head_loss_weight[i]
            else:
                # Run forward on inactive head to update BN running stats.
                # head(x) returns nested tuples/lists of Tensors; we flatten
                # them all and sum into a single scalar, which is later
                # multiplied by zero so gradients do not flow back.
                head_outputs = head(x)
                for t in _flatten_tensors(head_outputs):
                    unused_dummy = unused_dummy + t.sum()
        # Single zero dummy loss to satisfy DDP
        losses['loss_unused'] = unused_dummy * 0.0
        return losses
