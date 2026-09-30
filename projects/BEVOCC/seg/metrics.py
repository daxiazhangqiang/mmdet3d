# ------------------------------------------------------------------------
# RGBSegMetric：图像语义分割逐类 IoU + mIoU 指标（ignore_index=255）
#
# 需要 model.predict 在 data_samples 写入 pred_seg_map
# （GT gt_seg_map 由 PackRGBSegInputs 装入）。
#
# 计算方式（与标准语义分割 mIoU 一致）：
#   对每个类别 c：
#     inter_c = Σ_样本 (pred==c 且 gt==c) 的像素数
#     union_c = Σ_样本 (pred==c 或  gt==c) 的像素数
#     IoU_c   = inter_c / union_c
#   mIoU = mean(IoU_c)，mean 范围：
#     present_only=False：所有 0..num_classes-1 类别。
#     present_only=True ：仅 GT 中出现过的类别（Σgt_count_c > 0）。
#   255(ignore) 像素不参与统计。
# ------------------------------------------------------------------------
import torch

from mmengine.evaluator import BaseMetric
from mmdet3d.registry import METRICS


@METRICS.register_module()
class RGBSegMetric(BaseMetric):
    """语义分割逐类 IoU + mIoU 指标。

    Args:
        num_classes (int): 训练类别数。
        ignore_index (int): 忽略类别，默认 255。
        class_names (list[str] | None): 类别名，用于逐类 IoU 的键名
            （如 'IoU_floor'）；None 时用 'IoU_0' 等数字键。
        collect_device (str): 指标收集设备，默认 'cpu'。
        prefix (str): 指标前缀，默认 'rgbseg'。
        process_dataset_flag (list[int] | None): 只处理带这些 dataset_flag
            的样本，其余按样本追加占位 ()，保证与 ConcatDataset 对齐。
        present_only (bool): True 时 mIoU 只对 GT 中出现过的类别求均值。
    """

    def __init__(self,
                 num_classes=14,
                 ignore_index=255,
                 class_names=None,
                 collect_device='cpu',
                 prefix='rgbseg',
                 process_dataset_flag=None,
                 present_only=False,
                 **kwargs):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = list(class_names) if class_names else None
        self.process_dataset_flag = list(
            process_dataset_flag) if process_dataset_flag is not None else []
        self.present_only = present_only

    @staticmethod
    def _per_class_stats(pred, gt, num_classes, ignore_index):
        """跨样本累计每类 inter/union/gt_count。返回 dict 张量。"""
        pred = pred.reshape(-1).long()
        gt = gt.reshape(-1).long()
        valid = gt != ignore_index
        pred, gt = pred[valid], gt[valid]
        inter = torch.zeros(num_classes, dtype=torch.float64)
        union = torch.zeros(num_classes, dtype=torch.float64)
        gt_count = torch.zeros(num_classes, dtype=torch.float64)
        if gt.numel() > 0:
            for c in range(num_classes):
                pc = pred == c
                gc = gt == c
                inter[c] = (pc & gc).sum().float()
                union[c] = (pc | gc).sum().float()
                gt_count[c] = gc.sum().float()
        return dict(inter=inter, union=union, gt_count=gt_count)

    def process(self, data_batch, data_samples):
        # 多数据集评估：只处理属于 process_dataset_flag 的样本，其余按样本
        # 追加占位（），保证 results 与 ConcatDataset 的 cumulative_sizes 对齐。
        flag = data_samples[0].get(
            'dataset_flag') if isinstance(data_samples[0], dict) else None
        if self.process_dataset_flag and flag not in self.process_dataset_flag:
            for _ in data_samples:
                self.results.append(())
            return
        for ds in data_samples:
            if isinstance(ds, dict):
                pred = torch.as_tensor(ds['pred_seg_map']).long()
                gt = torch.as_tensor(ds['gt_seg_map']).long()
            else:
                pred = ds.pred_seg_map.long()
                gt = ds.gt_seg_map.long()
            self.results.append(
                self._per_class_stats(pred, gt, self.num_classes,
                                      self.ignore_index))

    def compute_metrics(self, results):
        results = [r for r in results if r]  # 去掉其他数据集占位 ()
        if not results:
            return dict(mIoU=0.0)
        inter = torch.stack([r['inter'] for r in results]).sum(0)
        union = torch.stack([r['union'] for r in results]).sum(0)
        gt_count = torch.stack([r['gt_count'] for r in results]).sum(0)
        iou = inter / (union + 1e-6)  # 每类 IoU（无样本的类 → 0/1e-6 ≈ 0）
        if self.present_only:
            present = gt_count > 0
            miou = iou[present].mean() if present.any() else iou.new_zeros(())
        else:
            miou = iou.mean()
        names = self.class_names or [str(i) for i in range(self.num_classes)]
        out = dict(mIoU=float(miou.item()))
        for c in range(self.num_classes):
            # 只在有像素参与（预测或 GT 出现过）时输出该类 IoU
            if union[c] > 0:
                out[f'IoU_{names[c]}'] = float(iou[c].item())
        return out
