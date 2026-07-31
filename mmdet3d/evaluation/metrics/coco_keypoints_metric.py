import os.path as osp
from typing import Dict, Optional, Sequence

from mmengine.fileio import get_local_path
from mmengine.logging import MessageHub, print_log
from xtcocotools.coco import COCO

from mmpose.evaluation import CocoMetric
from mmpose.evaluation.functional import transform_sigmas
from mmdet3d.registry import METRICS


@METRICS.register_module()
class CocoKeypointsMetric(CocoMetric):
    def __init__(self, *args, **kwargs):
        self.process_dataset_flag = kwargs.pop('process_dataset_flag', [])
        print_log(f"[{self.__class__.__name__}]only process dataset flag =" \
                  f"{self.process_dataset_flag}", logger='current')
        super().__init__(*args, **kwargs)

    def process(self, data_batch: Sequence[dict], data_samples: Sequence[dict]) -> None:
        if 'dataset_flag' not in data_samples[0]:
            raise KeyError(
                f"dataset_flag is not found in data_sample, please set "
                f"dataset_flag in the dataset to indicate which dataset "
                f"the sample belongs to.")

        if data_samples[0]['dataset_flag'] in self.process_dataset_flag:
            super().process(data_batch, data_samples)
        else:
            for data_sample in data_samples:
                self.results.append(())

    def compute_metrics(self, results: list) -> Dict[str, float]:
        print_log(f"[{self.__class__.__name__}][compute_metrics]" \
                  f"process_dataset_flag={self.process_dataset_flag},length="
                  f"{len(results)}", logger='current')
        # Fix CLASSES format for COCO: ('face',) → [{'id':1, 'name':'face'}]
        # gt_to_coco_json expects list of dict with 'id' and 'name', but
        # custom datasets like WIDERFace only have a tuple of class strings.
        classes = self.dataset_meta.get('CLASSES', [])
        if isinstance(classes, (tuple, list)) and len(classes) > 0:
            if isinstance(classes[0], str):
                self.dataset_meta['CLASSES'] = [
                    {'id': i + 1, 'name': c} for i, c in enumerate(classes)
                ]
        return super().compute_metrics(results)