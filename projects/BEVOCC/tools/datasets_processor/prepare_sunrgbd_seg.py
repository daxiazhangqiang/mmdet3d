"""SUN RGB-D 语义分割数据准备（供 BEVOCC 等使用）。

功能:
  1. `--resplit 0.8`：把 train/val 调整为 8:2（默认种子 2026），
     重生成 train_data_idx.txt / val_data_idx.txt，并基于已有 pkl 重分配
     sunrgbd_infos_{train,val}.pkl（不重写 points/*.bin）。
  2. `--gen-meta`：生成 data/sunrgbd/meta_info.json
     （37 类标准分类的 class_name / class_id / palette 等）。
  3. `--gen-seg-maps`：从 SUNRGBD2Dseg.mat 离线生成逐图 37 类分割 PNG
     到 sunrgbd_trainval/seg_label/，并保存原图-分割关联信息
     data/sunrgbd/seg_ann_infos.json。

评估结论：mmdet 系列 datapipeline 的 LoadAnnotations 期望按样本独立标注文件
（PNG/npy）经 data_prefix 映射读取；635MB 单体 HDF5 + h5py 引用读取在
dataloader 多 worker 下 IO 竞争严重且不符合 mmdet 风格，因此采用离线 PNG。

用法示例::

    python projects/BEVOCC/tools/prepare_sunrgbd_seg.py --resplit 0.8 --gen-meta --gen-seg-maps
"""

import argparse
import json
import os
import random

import cv2
import h5py
import mmengine
import numpy as np
from scipy import io as sio

SEG_MAT = 'OFFICIAL_SUNRGBD/SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/SUNRGBD2Dseg.mat'
SEG37_LIST = 'OFFICIAL_SUNRGBD/SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/seg37list.mat'

SPLIT_SEED = 2026


def load_seg37_names(data_root):
    m = sio.loadmat(os.path.join(data_root, SEG37_LIST),
                    squeeze_me=True, struct_as_record=False)
    return [str(x) for x in np.asarray(m['seg37list']).reshape(-1)]


def make_palette(n=37):
    """确定性 37 色调色板（RGB 0-255），与可视化脚本一致。"""
    import matplotlib.cm as cm
    colors = []
    for i in range(20):
        c = cm.get_cmap('tab20')(i)
        colors.append((int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)))
    for i in range(n - 20):
        c = cm.get_cmap('tab20b')(i)
        colors.append((int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)))
    return colors


# --------------------------------------------------------------------------- #
# 1) 8:2 划分
# --------------------------------------------------------------------------- #
def resplit_trainval(data_root, ratio=0.8, seed=SPLIT_SEED):
    trainval = os.path.join(data_root, 'sunrgbd_trainval')
    # 读取旧 pkl 拼成全集
    old_train = mmengine.load(
        os.path.join(data_root, 'sunrgbd_infos_train.pkl'))
    old_val = mmengine.load(os.path.join(data_root, 'sunrgbd_infos_val.pkl'))
    metainfo = old_train['metainfo']
    all_list = old_train['data_list'] + old_val['data_list']
    assert len(all_list) == 10335, f'pkl 样本数异常: {len(all_list)}'

    def _idx(entry):
        return int(entry['lidar_points']['lidar_path'].split('.')[0])

    by_idx = {_idx(e): e for e in all_list}
    assert len(by_idx) == 10335

    all_ids = list(range(1, 10336))
    rng = random.Random(seed)
    rng.shuffle(all_ids)
    n_train = int(round(10335 * ratio))
    train_ids = sorted(all_ids[:n_train])
    val_ids = sorted(all_ids[n_train:])
    print(f'8:2 划分 (seed={seed}): train={len(train_ids)} val={len(val_ids)}')

    def _write_idx(path, ids):
        with open(path, 'w') as f:
            f.write(''.join(f'{i}\n' for i in ids))

    _write_idx(os.path.join(trainval, 'train_data_idx.txt'), train_ids)
    _write_idx(os.path.join(trainval, 'val_data_idx.txt'), val_ids)

    def _pkl(ids):
        dl = []
        for i in ids:
            e = by_idx[i]
            # 添加分割标注路径（相对 data_root），便于 BEVOCC 语义分割训练
            e = dict(e)
            e['seg_path'] = os.path.join('sunrgbd_trainval', 'seg_label',
                                         f'{i:06d}.png')
            dl.append(e)
        return {'metainfo': metainfo, 'data_list': dl}

    mmengine.dump(_pkl(train_ids),
                  os.path.join(data_root, 'sunrgbd_infos_train.pkl'), 'pkl')
    mmengine.dump(_pkl(val_ids),
                  os.path.join(data_root, 'sunrgbd_infos_val.pkl'), 'pkl')
    print('  已重写 sunrgbd_infos_{train,val}.pkl (data_list 带 seg_path)')
    return train_ids, val_ids


# --------------------------------------------------------------------------- #
# 2) meta_info.json
# --------------------------------------------------------------------------- #
def gen_meta_info(data_root, train_ids, val_ids):
    names37 = load_seg37_names(data_root)
    palette = make_palette(37)
    meta = {
        'dataset': 'sunrgbd',
        'task': 'semantic_segmentation',
        'seg_scheme': 'SUNRGBD 37-class (seg37list, 1-based, 0=unlabeled)',
        'num_classes': 37,
        'image_size': [530, 730],  # H, W
        'class_name': names37,
        'class_id': list(range(1, 38)),
        'name2id': {n: i + 1 for i, n in enumerate(names37)},
        'palette': [list(c) for c in palette],
        'split': {
            'train': len(train_ids),
            'val': len(val_ids),
            'ratio': '8:2',
            'seed': SPLIT_SEED,
        },
        'image_dir': 'sunrgbd_trainval/image',
        'seg_dir': 'sunrgbd_trainval/seg_label',
    }
    out = os.path.join(data_root, 'meta_info.json')
    with open(out, 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f'已生成 {out}')


# --------------------------------------------------------------------------- #
# 3) 离线分割 PNG + 关联信息
# --------------------------------------------------------------------------- #
def gen_seg_maps(data_root, train_ids, val_ids):
    seg_label_dir = os.path.join(data_root, 'sunrgbd_trainval', 'seg_label')
    os.makedirs(seg_label_dir, exist_ok=True)

    seg_path = os.path.join(data_root, SEG_MAT)
    f = h5py.File(seg_path, 'r')
    seg_grp = f['SUNRGBD2Dseg']
    n = seg_grp['seglabel'].shape[0]
    train_set = set(train_ids)
    val_set = set(val_ids)
    data_list = []
    for i in range(n):
        idx = i + 1
        ref = seg_grp['seglabel'][i, 0]
        seg = np.asarray(f[ref][:]).T.astype(np.uint8)  # (H, W) 与图像对齐
        png = os.path.join(seg_label_dir, f'{idx:06d}.png')
        cv2.imwrite(png, seg)
        split = 'train' if idx in train_set else 'val'
        data_list.append({
            'sample_idx': idx,
            'split': split,
            'image_path': os.path.join('sunrgbd_trainval', 'image',
                                       f'{idx:06d}.jpg'),
            'seg_path': os.path.join('sunrgbd_trainval', 'seg_label',
                                     f'{idx:06d}.png'),
        })
        if (i + 1) % 2000 == 0:
            print(f'  已生成分割图 {i+1}/{n}')
    f.close()

    ann = {
        'dataset': 'sunrgbd',
        'task': 'semantic_segmentation',
        'seg_scheme': 'SUNRGBD 37-class',
        'num_samples': len(data_list),
        'data_list': data_list,
    }
    out = os.path.join(data_root, 'seg_ann_infos.json')
    with open(out, 'w') as f:
        json.dump(ann, f, indent=1, ensure_ascii=False)
    print(f'已生成 {out}（{len(data_list)} 条 原图-分割 关联）')


def parse_args():
    ap = argparse.ArgumentParser(description='SUN RGB-D 分割数据准备')
    ap.add_argument('--data-root', default='data/sunrgbd')
    ap.add_argument('--resplit', type=float, default=0.8,
                    help='train 占比（默认 0.8），传 None 跳过')
    ap.add_argument('--gen-meta', action='store_true', help='生成 meta_info.json')
    ap.add_argument('--gen-seg-maps', action='store_true',
                    help='离线生成分割 PNG + 关联 json')
    return ap.parse_args()


def main():
    args = parse_args()
    data_root = args.data_root
    train_ids = val_ids = None
    if args.resplit:
        train_ids, val_ids = resplit_trainval(data_root, args.resplit)
    if args.gen_meta:
        if train_ids is None:
            train_ids, val_ids = resplit_trainval(data_root, args.resplit)
        gen_meta_info(data_root, train_ids, val_ids)
    if args.gen_seg_maps:
        if train_ids is None:
            train_ids, val_ids = resplit_trainval(data_root, args.resplit)
        gen_seg_maps(data_root, train_ids, val_ids)
    print('完成！')


if __name__ == '__main__':
    main()
