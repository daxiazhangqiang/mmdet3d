# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Union

from mmengine.logging import print_log

from mmdet.datasets import CocoDataset
from mmdet3d.registry import DATASETS


@DATASETS.register_module()
class CocoDatasetExt(CocoDataset):
    """Extended COCO dataset with bbox size filtering.

    Args:
        min_bbox (list[int] | tuple[int], optional): Minimum bbox height and
            width. Bboxes with H < min_bbox[0] or W < min_bbox[1] will be
            filtered out. Defaults to None (no filtering).
    """

    def __init__(self, *args, min_bbox: list = None, **kwargs):
        self.min_bbox = min_bbox
        print_log(f'CocoDatasetExt will filter small bbox:[H,W] < {self.min_bbox}',
            logger='current')
        super().__init__(*args, **kwargs)

    def parse_data_info(self, raw_data_info: dict) -> Union[dict, List[dict]]:
        """Parse raw annotation to target format, with optional bbox filtering.

        Args:
            raw_data_info (dict): Raw data information loaded from ann_file.

        Returns:
            Union[dict, List[dict]]: Parsed annotation.
        """
        data_info = super().parse_data_info(raw_data_info)

        if self.min_bbox is not None:
            min_h, min_w = self.min_bbox[0], self.min_bbox[1]
            instances = data_info.get('instances', [])
            filtered_instances = []
            for inst in instances:
                x1, y1, x2, y2 = inst['bbox']
                w = x2 - x1
                h = y2 - y1
                if w >= min_w and h >= min_h:
                    filtered_instances.append(inst)
                # else:
                #     print_log(
                #         f'[{data_info["img_path"]}] filter small bbox '
                #         f'[h={h:.0f}, w={w:.0f}] < min_bbox=[{min_h}, {min_w}]',
                #         logger='current',
                #         level='DEBUG')
            data_info['instances'] = filtered_instances

        return data_info
