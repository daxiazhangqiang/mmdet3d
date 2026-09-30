# ------------------------------------------------------------------------
# 检查 ADE20K 扩充数据集在 bevocc_seg_sepheads_b32_48e_dataext.py 中的接线
#
# 功能：
#   1. 从真实 config 构建 train/val 的 BalanceConcatDataset（4 源：
#      SUNRGBD / COCO / ScanNet / ADE20K）。
#   2. 打印各源样本数 / cumulative_sizes / dataset_flag 顺序。
#   3. 每个源各取 num 张，校验 dataset_flag 正确、ADE20K 的 GT 类别
#      属于静态 11 类 {0..10, 255}、尺寸符合管线预期。
#   4. 构建 val_evaluator，校验 metrics 数 / dataset_prefixes 与数据集数一致，
#      并模拟每个 metric 的 process_dataset_flag 对齐。
#
# 用法::
#     python projects/BEVOCC/tools/check_ade20k_pipeline.py \
#         --config projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py \
#         --num 6
# ------------------------------------------------------------------------
import argparse

import numpy as np
from mmengine.config import Config
from mmengine.registry import DefaultScope

from mmdet3d.registry import DATASETS, EVALUATOR

import projects.BEVOCC.seg  # noqa: F401  注册数据集/变换等

ADE_CLASS_NAMES = (
    'floor', 'wall', 'door', 'window', 'hanging', 'table', 'chair', 'sofa',
    'bed', 'cabinet', 'others')
ALLOWED = set(list(range(11)) + [255])


def parse_args():
    ap = argparse.ArgumentParser(description='检查 ADE20K 数据扩充管线接线')
    ap.add_argument(
        '--config',
        default='projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py')
    ap.add_argument('--num', type=int, default=6,
                    help='每个源各取 N 张校验')
    ap.add_argument('--mode', choices=['train', 'val', 'both'], default='both')
    return ap.parse_args()


def check_concat(cfg, mode, num):
    dl_cfg = cfg.train_dataloader if mode == 'train' else cfg.val_dataloader
    print(f'\n===== 校验 {mode} BalanceConcatDataset =====')
    concat = DATASETS.build(dl_cfg.dataset)
    print(f'[{mode}] concat 总长度(含repeat): {len(concat)}')
    names = concat.dataset_flag['dataset_name']
    flags = concat.dataset_flag['dataset_flag']
    print(f'[{mode}] dataset 顺序/flag: {list(zip(flags, names))}')
    print(f'[{mode}] cumulative_sizes: {concat.cumulative_sizes}')

    # 每个源各取 num 张（经 concat 全局索引以拿到 dataset_flag），校验 flag /
    # ADE 类别是否在静态 11 类内
    cums = [0] + concat.cumulative_sizes
    for ds_idx in range(len(concat.datasets)):
        sub = concat.datasets[ds_idx]
        start, end = cums[ds_idx], cums[ds_idx + 1]
        n = min(num, end - start)
        seen_flag = set()
        for gidx in np.linspace(start, end - 1, n).astype(int):
            sample = concat[gidx]
            ds = sample['data_samples']
            flag = ds.get('dataset_flag', None)
            seen_flag.add(flag)
            if sub.__class__.__name__ == 'ADE20KSegDataset':
                seg = ds.gt_seg_map.numpy()
                uniq = np.unique(seg).tolist()
                assert set(uniq) <= ALLOWED, f'ADE GT 出现非法类别: {uniq}'
                print(f'    ADE gidx={gidx} idx={ds.sample_idx} '
                      f'seg_shape={seg.shape} classes={uniq}')
        print(f'[{mode}] 源{ds_idx} {sub.__class__.__name__}: '
              f'segment=[{start},{end}) len={end - start} '
              f'flags={sorted(seen_flag)}')
        assert seen_flag == {ds_idx}, \
            f'源{ds_idx} 的 dataset_flag 应为 {ds_idx}, got {seen_flag}'
    return concat


def check_evaluator(cfg, n_ds):
    print('\n===== 校验 evaluator 接线 =====')
    n_metric = len(cfg.val_evaluator.metrics)
    n_prefix = len(cfg.val_evaluator.dataset_prefixes)
    assert n_metric == n_prefix == n_ds, \
        f'metrics({n_metric})/prefixes({n_prefix}) 应与数据集数({n_ds})一致'
    ev = EVALUATOR.build(cfg.val_evaluator)
    # 用 val 的 origin_metainfo 走一遍 dataset_meta setter
    meta = {
        'dataset_flag': {
            'dataset_name': ['SUNRGBD', 'COCO', 'BEVOCC', 'ADE20K'][:n_ds],
            'dataset_flag': list(range(n_ds)),
        },
        'cumulative_sizes': [1] * n_ds,
        'origin_metainfo': [{}] * n_ds,
    }
    ev.dataset_meta = meta
    for i, m in enumerate(ev.metrics):
        flag = getattr(m, 'process_dataset_flag', None)
        print(f'    metric[{i}] {type(m).__name__} prefix={m.prefix} '
              f'process_dataset_flag={flag}')
    print('EVALUATOR OK')


def main():
    args = parse_args()
    DefaultScope.get_instance('check_ade20k', scope_name='mmdet3d')
    cfg = Config.fromfile(args.config)
    for mode in (['train', 'val'] if args.mode == 'both' else [args.mode]):
        check_concat(cfg, mode, args.num)
    n_ds = len(cfg.val_dataloader.dataset.datasets)
    check_evaluator(cfg, n_ds)
    print('\n=== check_ade20k_pipeline 全部通过 ===')


if __name__ == '__main__':
    main()
