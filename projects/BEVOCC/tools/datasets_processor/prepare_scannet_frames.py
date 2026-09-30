# ------------------------------------------------------------------------
# 为 scannet_frames_25k 生成 scannet_frames_infos.json（仿 prepare_ade20k_seg.py）
#
# 用法::
#     python projects/BEVOCC/tools/prepare_scannet_frames.py
#
# 输入：/root/autodl-tmp/data/scannet_frames_25k/scannet_frames_25k/
#   （sceneXXXX_YY/{color,label,pose,depth,instance}, intrinsics_*.txt）
#   每帧 label/*.png = ScanNet combined 41 类（0~40），1~37 与 SUNRGBD seg37 同源。
# 输出：data/scannet_frames_25k/scannet_frames_infos.json
#   data_list 每条: {sample_idx, split, img_path, seg_path, height, width,
#                    mapped_ratio}
#
# mapped_ratio = 映射到 SUNRGBD 静态 11 类(0~10) 的像素占比（person(31)/other
# (38~40)/0=未标注 不计入），prepare 阶段预计算，数据集按 min_mapped_ratio 过滤。
#
# split：按 scene 划分（val 取按字典序排序后每第 10 个 scene），避免同场景
#   相邻近重复帧 train/val 泄漏。
# ------------------------------------------------------------------------
import json
import os
import os.path as osp

import cv2
import numpy as np

# 直接复用 SUNRGBD 的 37-> 映射（ScanNet 1~37 同号同义），person(31) 静态头忽略
from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset

SRC_ROOT = '/root/autodl-tmp/data/scannet_frames_25k/scannet_frames_25k'
OUT_JSON = 'data/scannet_frames_25k/scannet_frames_infos.json'
VAL_EVERY = 10  # 每第 N 个 scene 进 val

_mapping = dict(SUNRGBDSegDataset._class_mapping)
_mapping.pop(31, None)  # person -> ignore
_MAPPED = np.zeros(256, dtype=bool)
for _raw in _mapping:
    _MAPPED[int(_raw) % 256] = True


def main():
    assert osp.isdir(SRC_ROOT), f'源目录不存在: {SRC_ROOT}'
    scenes = sorted(d for d in os.listdir(SRC_ROOT)
                    if osp.isdir(osp.join(SRC_ROOT, d)) and d.startswith('scene'))
    print(f'scene 总数: {len(scenes)}')

    data_list = []
    sample_idx = 0
    n_train = n_val = 0
    n_skip = 0
    for si, sc in enumerate(scenes):
        split = 'val' if (si % VAL_EVERY == 0) else 'train'
        color_dir = osp.join(SRC_ROOT, sc, 'color')
        label_dir = osp.join(SRC_ROOT, sc, 'label')
        if not (osp.isdir(color_dir) and osp.isdir(label_dir)):
            continue
        jpgs = sorted(f for f in os.listdir(color_dir) if f.endswith('.jpg'))
        for f in jpgs:
            stem = osp.splitext(f)[0]
            label_p = osp.join(label_dir, stem + '.png')
            if not osp.exists(label_p):
                n_skip += 1
                continue
            seg = cv2.imread(label_p, cv2.IMREAD_UNCHANGED)
            if seg is None:
                n_skip += 1
                continue
            h, w = seg.shape[:2]
            ratio = float(_MAPPED[seg].mean())
            data_list.append(dict(
                sample_idx=sample_idx,
                split=split,
                img_path=osp.join(sc, 'color', f),
                seg_path=osp.join(sc, 'label', stem + '.png'),
                height=int(h),
                width=int(w),
                mapped_ratio=round(ratio, 6)))
            sample_idx += 1
            if split == 'train':
                n_train += 1
            else:
                n_val += 1
    print(f'总帧数: {len(data_list)} (train {n_train} / val {n_val}, '
          f'缺 label 跳过 {n_skip})')
    os.makedirs(osp.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w') as fp:
        json.dump({'data_list': data_list}, fp)
    print(f'写入 {OUT_JSON}')


if __name__ == '__main__':
    main()
