# ------------------------------------------------------------------------
# PETR BEVSeg 车道分割评估指标（mmdet3d 1.x / mmengine 版）
#
# 与旧版 MultiCustomNuScenesDataset.evaluate 一致：对每个样本把
# 预测车道图（阈值化后）与 GT 地图逐类（dri/lan/vie）统计 inter/union，
# 汇总后计算逐类 IoU 与平均 mIoU。
#
# 需要 model.predict 在 data_samples 里写入：
#   - pred_lane_map : (3, lane_map_size^2) float，车道=1
#   - gt_map        : (3, lane_map_size, lane_map_size) 原始 GT（车道=1）
# ------------------------------------------------------------------------
import torch

from mmengine.evaluator import BaseMetric
from mmdet3d.registry import METRICS


@METRICS.register_module()
class LaneSegMetric(BaseMetric):
    """BEVSeg 车道分割 IoU 指标（3 类：dri / lan / vie）。"""

    def __init__(self, collect_device='cpu', prefix='lane', **kwargs):
        super().__init__(collect_device=collect_device, prefix=prefix)

    def process(self, data_batch, data_samples):
        """收集每个样本的逐类 inter/union。

        mmengine Evaluator.process 会把 BaseDataElement 转成 dict
        （data_sample.to_dict()），因此这里统一按 dict 访问。
        """
        for ds in data_samples:
            if isinstance(ds, dict):
                pred = torch.as_tensor(ds['pred_lane_map']).float()  # (3, N)
                gt = torch.as_tensor(ds['gt_map']).float()  # (3, s, s)
            else:
                pred = ds.pred_lane_map.float()
                gt = ds.gt_map
            gt_flat = gt.reshape(3, -1)
            gt_bin = (gt_flat >= 0.5).float()
            pred_bin = pred
            inter = (pred_bin * gt_bin).sum(-1)  # (3,)
            union = ((pred_bin + gt_bin) > 0).sum(-1)  # (3,)
            self.results.append(dict(inter=inter, union=union))

    def compute_metrics(self, results):
        """汇总计算逐类 IoU 与平均 mIoU。"""
        inter = torch.stack([r['inter'] for r in results]).sum(0)  # (3,)
        union = torch.stack([r['union'] for r in results]).sum(0)  # (3,)
        iou = inter / (union + 1e-6)
        metrics = {
            'iou_dri': float(iou[0].item()),
            'iou_lan': float(iou[1].item()),
            'iou_vie': float(iou[2].item()),
            'miou': float(iou.mean().item()),
        }
        return metrics
