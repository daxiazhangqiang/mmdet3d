from typing import (
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    Dict
)

import logging
import bisect
from mmengine.utils import is_seq_of
from torch.utils.data import ConcatDataset
from mmengine.dataset import force_full_init, BaseDataset
from mmengine.logging import print_log
from mmdet.registry import DATASETS

@DATASETS.register_module()
class BalanceConcatDataset(ConcatDataset):
    def __init__(self, datasets=[], repeat_factors=[], **kwargs):
        self.datasets = []
        for _, dataset in enumerate(datasets):
            if isinstance(dataset, dict):
                self.datasets.append(DATASETS.build(dataset))
            elif isinstance(dataset, BaseDataset):
                self.datasets.append(dataset)
            else:
                raise TypeError(
                    'elements in datasets sequence should be config or '
                    f'`BaseDataset` instance, but got {type(dataset)}')
        super().__init__(self.datasets)
        self.test_mode = kwargs.get("test_mode", False)
        # test mode check
        for s_dataset in self.datasets:
            assert hasattr(s_dataset, "test_mode") and self.test_mode == s_dataset.test_mode, \
                f"test_mode not equal for {self.__class__.__name__},{s_dataset.__class__.__name__}"
        # dataset len overide 
        self.origin_len = [len(s_dataset) for s_dataset in self.datasets]
        if repeat_factors and is_seq_of(repeat_factors, (int,float)):
            assert len(repeat_factors) == len(self.datasets), f"len(repeat_factors)" \
                f"need to be the same length of concated datasets number"
            self.repeat_len = list(map(int, [self.origin_len[i]*repeat_factors[i] \
                                            for i in range(len(repeat_factors))]))
            print_log(f"[{self.__class__.__name__}]origin_len={self.origin_len}," \
                      f"repeat_len={self.repeat_len}",'current')

        #overwrite self.cumulative_sizes
        self.cumulative_sizes = self.cumsum_len(self.repeat_len)
        # dataset name and flag
        self.dataset_flag = {"dataset_name":[], "dataset_flag":[]}
        origin_metainfo = []
        for flag, s_dataset in enumerate(self.datasets):
            self.dataset_flag["dataset_name"].append(s_dataset.__class__.__name__)
            self.dataset_flag["dataset_flag"].append(flag)
            origin_metainfo.append(s_dataset.metainfo)
        print_log(f"[{self.__class__.__name__}][{'val' if self.test_mode else 'train'}]" \
                  f"dataset_flag={self.dataset_flag}", 'current')
        # set metainfo
        self.metainfo = {"dataset_flag": self.dataset_flag,
                        "cumulative_sizes": self.cumulative_sizes,
                        "origin_metainfo": origin_metainfo}

    @staticmethod
    def cumsum_len(lst):
        res = []
        s = 0
        for v in lst:
            s += v
            res.append(s)

        return res
    
    def __getitem__(self, idx):
        dataset_idx, sample_idx = self._get_ori_dataset_idx(idx)
        data = self.datasets[dataset_idx][sample_idx]
        # add meta info : dataset_name and dataset_flag
        data['data_samples'].set_metainfo({
            "dataset_name":self.dataset_flag["dataset_name"][dataset_idx],
            "dataset_flag":self.dataset_flag["dataset_flag"][dataset_idx]})
        return data
    
    def _get_ori_dataset_idx(self, idx: int) -> Tuple[int, int]:
        """Convert global idx to local index.

        Args:
            idx (int): Global index of ``RepeatDataset``.

        Returns:
            Tuple[int, int]: The index of ``self.datasets`` and the local
            index of data.
        """
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    f'absolute value of index({idx}) should not exceed dataset'
                    f'length({len(self)}).')
            idx = len(self) + idx
        # Get `dataset_idx` to tell idx belongs to which dataset.
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        # Get the inner index of single dataset.
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]

        sample_idx = sample_idx % self.origin_len[dataset_idx]
        return dataset_idx, sample_idx

    def __len__(self):
        return sum(self.repeat_len)
    


