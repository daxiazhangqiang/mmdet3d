import datetime
import itertools
import torch
import os.path as osp
import tempfile
import numpy as np
from terminaltables import AsciiTable
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union
from mmengine.evaluator import BaseMetric
from mmengine.logging import print_log
from mmengine.fileio import dump, get_local_path, load
from mmengine.logging import MMLogger
from mmdet.evaluation.metrics import CocoMetric
from mmdet.datasets.api_wrappers import COCO, COCOeval, COCOevalMP
from mmdet.registry import METRICS
from mmdet.structures.mask import encode_mask_results
from mmdet3d.registry import METRICS

@METRICS.register_module()
class CocoExtMetric(CocoMetric):
    def __init__(self, *args, **kwargs):
        self.process_dataset_flag = kwargs.pop('process_dataset_flag', [])
        print_log(f"[{self.__class__.__name__}]only process dataset flag =" \
                  f"{self.process_dataset_flag}", logger='current')
        super().__init__(*args, **kwargs)
    
    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        if 'dataset_flag' not in data_samples[0] or \
            'dataset_flag' in data_samples[0] and data_samples[0]['dataset_flag'] in \
                        self.process_dataset_flag :
            super().process(data_batch, data_samples)
        else:
            self.results.append(())

    def compute_metrics(self, results: list) -> Dict[str, float]:
        print_log(f"[{self.__class__.__name__}][compute_metrics]" \
                  f"process_dataset_flag={self.process_dataset_flag},length="
                  f"{len(results)}", logger='current')
        return super().compute_metrics(results)
    