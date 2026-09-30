# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# PETR 3D 车道线 / BEVSeg 检测器（mmdet3d 1.x 移植版）。
# 前向（extract_feat / _forward）与检测版 PETR 完全一致，仅 head 换为
# PETRHead_seg。支持：
#   - _forward  （ONNX 导出）
#   - loss      （训练：head.loss 对 all_lane_preds 与 data_samples.maps 算损失）
#   - predict   （验证/推理：阈值化 last layer lane 预测存入 data_samples）
# ------------------------------------------------------------------------
import copy

import torch

from mmdet3d.registry import MODELS

from .petr import PETR


@MODELS.register_module()
class Petr3D_seg(PETR):
    """PETR 3D lane/bevseg detector (mmdet3d 1.x port).

    复用 PETR 的 extract_img_feat / extract_feat / _forward，head 为
    PETRHead_seg，输出 all_lane_preds。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _get_img_and_metas(self, inputs, data_samples):
        img = inputs['img'] if 'img' in inputs else inputs['imgs']
        batch_img_metas = [ds.metainfo for ds in data_samples]
        batch_img_metas = copy.deepcopy(batch_img_metas)
        batch_img_metas = self.add_lidar2img(img, batch_img_metas)
        return img, batch_img_metas

    def loss(self,
             inputs=None,
             data_samples=None,
             mode=None,
             **kwargs):
        """训练：前向 -> head -> 车道分割损失。

        data_samples[i].maps : (3, lane_map_size^2) 二值化+翻转的 GT
            （由 Pack3DDetInputs_lane 装入），传给 head.loss 作为 gt_lanes。
        """
        img, batch_img_metas = self._get_img_and_metas(inputs, data_samples)
        img_feats = self.extract_feat(img=img, img_metas=batch_img_metas)
        outs = self.pts_bbox_head(img_feats, batch_img_metas)

        gt_lanes = [ds.maps for ds in data_samples]
        gt_bboxes_3d = [
            ds.gt_instances_3d.bboxes_3d
            if ds.gt_instances_3d is not None and 'bboxes_3d'
            in ds.gt_instances_3d else None for ds in data_samples
        ]
        gt_labels_3d = [
            ds.gt_instances_3d.labels_3d
            if ds.gt_instances_3d is not None and 'labels_3d'
            in ds.gt_instances_3d else None for ds in data_samples
        ]
        losses = self.pts_bbox_head.loss(gt_bboxes_3d, gt_labels_3d, outs,
                                         gt_lanes)
        return losses

    def predict(self,
                inputs=None,
                data_samples=None,
                mode=None,
                **kwargs):
        """验证/推理：前向 -> 阈值化 last layer 车道预测存入 data_samples。

        每个 data_samples 增加：
          - pred_lane_map  (Tensor): (3, lane_map_size^2) float，车道=1
          - pred_lane_map_img (Tensor): (3, lane_map_size, lane_map_size)，
            供可视化
        """
        img, batch_img_metas = self._get_img_and_metas(inputs, data_samples)
        img_feats = self.extract_feat(img=img, img_metas=batch_img_metas)
        outs = self.pts_bbox_head(img_feats, batch_img_metas)

        all_lane_preds = outs['all_lane_preds']  # (num_dec, B, 3, N)
        lane_preds = all_lane_preds[-1]  # (B, 3, N)
        s = self.pts_bbox_head.lane_map_size
        for i, ds in enumerate(data_samples):
            pred = lane_preds[i].sigmoid()  # (3, N)
            pred_bin = (pred >= 0.43).float()  # 与旧版阈值一致
            ds.pred_lane_map = pred_bin
            ds.pred_lane_map_img = pred_bin.view(3, s, s)
            if ds.get('gt_map') is not None:
                ds.gt_map_img = ds.gt_map  # (3, s, s) 原始（车道=1）
        return data_samples
