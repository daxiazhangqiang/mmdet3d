"""可视化 data/sunrgbd 数据集（暂用作语义分割）。

功能:
  1. 检查数据集正确性，统计 train/val 有对应 37 类语义分割标注的图片数量。
  2. 可视化语义分割：语义分割图 + 原图叠加（默认 alpha=0.5），
     同时输出 RGB 原图与 37 类伪彩分割图。
  3. `--stats`：统计包含 person/cat/dog 的图片数量
     （person 用 37 类分割第 31 类；cat/dog 用原始分割 seglabelall，
     类别索引来自 seglistall.mat）。

数据来源:
  - 图像: data/sunrgbd/sunrgbd_trainval/image/{idx:06d}.jpg
  - 37 类分割: OFFICIAL_SUNRGBD/SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/
               SUNRGBD2Dseg.mat 的 seglabel 字段（值 1~37，0=未标注）
  - 原始分割(含 cat/dog): 同文件 seglabelall 字段（值对应 seglistall）
  - 类别名: seg37list.mat / seglistall.mat

用法示例::

    # 检查 + 可视化 train 前 5 张，输出到 work_dirs/sunrgbd_vis
    python projects/BEVOCC/tools/visualize_sunrgbd_dataset.py --split train --num 5 \
        --out work_dirs/sunrgbd_vis

    # 统计 person/cat/dog 图片数
    python projects/BEVOCC/tools/visualize_sunrgbd_dataset.py --stats
"""

import argparse
import json
import os
import random
import sys

import cv2
import h5py
import numpy as np
from scipy import io as sio

# SUNRGBD2Dseg.mat 是 MATLAB v7.3(HDF5)，需 h5py；seg37list/seglistall 是 v5 用 scipy。
SEG_MAT = 'SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/SUNRGBD2Dseg.mat'
SEG37_LIST = 'SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/seg37list.mat'
SEGLIST_ALL = 'SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/seglistall.mat'

# 37 类分割里 person 的类别号 (1-based, 与 seg37list 对应)
PERSON_37 = 31
# 原始分割(seglistall)里 cat / dog / person / toy dog 的类别号 (1-based)
RAW_CAT = 4920
RAW_DOG = 2338
RAW_PERSON = 5690
RAW_TOY_DOG = 3732


def make_37_colors():
    """用 matplotlib 的 tab20 系列生成 37 个不同颜色（BGR, 供 cv2 使用）。"""
    import matplotlib.cm as cm
    cmap = cm.get_cmap('tab20')
    b1 = cm.get_cmap('tab20b')
    colors = []
    # 前 20 个来自 tab20
    for i in range(20):
        c = cmap(i)
        colors.append((int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)))
    # 再取 tab20b 前 17 个补足 37
    for i in range(17):
        c = b1(i)
        colors.append((int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)))
    colors[0] = (0, 0, 0)  # 1-based: 0 号(未标注) 用黑色，实际第一个类用 colors[0]... 见下
    return np.array(colors, dtype=np.uint8)


# 37 类 (1-based) 调色板：idx = 类别号
NYU_SUNRGBD_COLORS = np.zeros((38, 3), dtype=np.uint8)
_pal = make_37_colors()
# make_37_colors 第 0 个给了黑色(未标注)，这里 1~37 用第 1~37 个
NYU_SUNRGBD_COLORS[1:] = _pal[:37]


def load_class_names(official_dir):
    base = os.path.join(official_dir, 'SUNRGBDtoolbox', 'SUNRGBDtoolbox',
                        'Metadata')
    m37 = sio.loadmat(os.path.join(base, 'seg37list.mat'),
                      squeeze_me=True, struct_as_record=False)
    names37 = [str(x) for x in np.asarray(m37['seg37list']).reshape(-1)]
    mall = sio.loadmat(os.path.join(base, 'seglistall.mat'),
                       squeeze_me=True, struct_as_record=False)
    names_all = [str(x) for x in np.asarray(mall['seglistall']).reshape(-1)]
    return names37, names_all


def get_seg_mat(official_dir):
    return os.path.join(official_dir, SEG_MAT)


def load_colors_from_meta(data_root):
    """从 data/sunrgbd/meta_info.json 的 palette 读取 37 类颜色（转 BGR）。

    与图例脚本 draw_sunrgbd_legend.py 使用同一 palette，保证颜色一致。
    返回 (38, 3) uint8 BGR，index = class_id(1~37)，0 号未标注为黑。
    若 meta 缺失，则回退到内置生成（tab20 + tab20b，与 prepare 脚本一致）。
    """
    meta_path = os.path.join(data_root, 'meta_info.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        palette = meta['palette']  # list of [r, g, b]
        colors = np.zeros((38, 3), dtype=np.uint8)
        for i, rgb in enumerate(palette[:37]):
            b, g, r = int(rgb[2]), int(rgb[1]), int(rgb[0])
            colors[i + 1] = (b, g, r)
        return colors
    print('警告: 未找到 meta_info.json，使用内置配色（可能与图例不一致）')
    return NYU_SUNRGBD_COLORS


def colorize(seg, colors=NYU_SUNRGBD_COLORS):
    """37 类 label map -> BGR 彩色图（值 0 为未标注/黑）。

    colors 应来自 meta_info.json palette（load_colors_from_meta），
    与图例保持一致。
    """
    h, w = seg.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    seg_u8 = seg.astype(np.int32)
    for cid in np.unique(seg_u8):
        cid = int(cid)
        if 0 <= cid < len(colors):
            out[seg_u8 == cid] = colors[cid]
    return out


def overlay(rgb, seg, alpha, colors=NYU_SUNRGBD_COLORS):
    seg_color = colorize(seg, colors)
    return cv2.addWeighted(rgb, 1.0 - alpha, seg_color, alpha, 0)


def find_samples(split_dir, idx_file):
    """读取 train/val 索引文件，返回有序 id 列表。"""
    with open(idx_file) as f:
        ids = [int(x.strip()) for x in f if x.strip()]
    return ids


def check_dataset(data_root):
    """统计 train/val 有对应 37 类分割标注的图片数量。"""
    trainval = os.path.join(data_root, 'sunrgbd_trainval')
    image_dir = os.path.join(trainval, 'image')
    n_img = len(os.listdir(image_dir))
    train_ids = find_samples(trainval, os.path.join(trainval, 'train_data_idx.txt'))
    val_ids = find_samples(trainval, os.path.join(trainval, 'val_data_idx.txt'))
    # 有对应图像的样本
    train_have = [i for i in train_ids
                  if os.path.exists(os.path.join(image_dir, f'{i:06d}.jpg'))]
    val_have = [i for i in val_ids
                if os.path.exists(os.path.join(image_dir, f'{i:06d}.jpg'))]
    # 有 37 类分割标注（SUNRGBD2Dseg.mat 覆盖全部 10335 张，做一次统计）
    print(f'== 数据集检查 ==')
    print(f'  sunrgbd_trainval/image 总数: {n_img}')
    print(f'  train 索引: {len(train_ids)} 张，有对应图像: {len(train_have)} 张')
    print(f'  val   索引: {len(val_ids)} 张，有对应图像: {len(val_have)} 张')
    return train_ids, val_ids, train_have, val_have


def visualize(data_root, split_ids, split_name, official_dir, out_dir, num,
              alpha):
    os.makedirs(out_dir, exist_ok=True)
    seg_path = get_seg_mat(official_dir)
    f = h5py.File(seg_path, 'r')
    seg_grp = f['SUNRGBD2Dseg']
    image_dir = os.path.join(data_root, 'sunrgbd_trainval', 'image')
    names37, _ = load_class_names(official_dir)
    # 从 meta_info.json 读取 palette（与图例一致）
    colors = load_colors_from_meta(data_root)
    sel = split_ids[:num] if num >= 0 else split_ids
    for idx in sel:
        rgb_path = os.path.join(image_dir, f'{idx:06d}.jpg')
        rgb = cv2.imread(rgb_path)
        if rgb is None:
            print(f'  跳过 {idx}: 图像不存在 {rgb_path}')
            continue
        ref = seg_grp['seglabel'][idx - 1, 0]
        # h5py 读 MATLAB v7.3 数组会转置（(W,H) -> (H,W)），需 .T 与图像对齐
        seg = np.asarray(f[ref][:]).T.astype(np.int32)
        cv2.imwrite(os.path.join(out_dir, f'{idx:06d}.jpg'), rgb)
        cv2.imwrite(os.path.join(out_dir, f'{idx:06d}_seg.png'),
                    colorize(seg, colors))
        cv2.imwrite(os.path.join(out_dir, f'{idx:06d}_seg_overlay.png'),
                    overlay(rgb, seg, alpha, colors))
        cls_present = [names37[c - 1] for c in np.unique(seg) if 1 <= c <= 37]
        print(f'  [{idx:06d}] RGB+37类分割+叠加(alpha={alpha}) '
              f'出现类别: {", ".join(cls_present[:12])}'
              f'{"..." if len(cls_present) > 12 else ""}')
    f.close()
    print(f'输出目录: {os.path.abspath(out_dir)}')


def stats(data_root, official_dir):
    """统计包含 person / cat / dog 的图片数量（跨全部 10335 张）。"""
    seg_path = get_seg_mat(official_dir)
    names37, names_all = load_class_names(official_dir)
    f = h5py.File(seg_path, 'r')
    seg_grp = f['SUNRGBD2Dseg']
    n = seg_grp['seglabel'].shape[0]
    print(f'== 语义分割标注图片总数: {n} ==')

    cnt = dict(person37=0, person_raw=0, cat=0, dog=0, toy_dog=0, any=0)
    examples = {k: [] for k in cnt}
    for i in range(n):
        ref37 = seg_grp['seglabel'][i, 0]
        lab37 = np.asarray(f[ref37][:]).astype(np.int32)
        has_person37 = np.any(lab37 == PERSON_37)

        ref_all = seg_grp['seglabelall'][i, 0]
        lab_all = np.asarray(f[ref_all][:]).astype(np.int32)
        has_person_raw = np.any(lab_all == RAW_PERSON)
        has_cat = np.any(lab_all == RAW_CAT)
        has_dog = np.any(lab_all == RAW_DOG)
        has_toydog = np.any(lab_all == RAW_TOY_DOG)
        if has_person37 or has_person_raw or has_cat or has_dog or has_toydog:
            cnt['any'] += 1
        for key, flag in (('person37', has_person37), ('person_raw',
                                                       has_person_raw),
                          ('cat', has_cat), ('dog', has_dog),
                          ('toy_dog', has_toydog)):
            if flag:
                cnt[key] += 1
                if len(examples[key]) < 5:
                    examples[key].append(i + 1)
        if (i + 1) % 2000 == 0:
            print(f'  ... 处理 {i+1}/{n}')
    f.close()

    print()
    print('== person/cat/dog 图片统计（按分割标注，1-based 样本号）==')
    print(f'  person (37类第{PERSON_37}类): {cnt["person37"]} 张')
    print(f'  person (原始类别{RAW_PERSON}): {cnt["person_raw"]} 张')
    print(f'  cat   (原始类别{RAW_CAT}): {cnt["cat"]} 张')
    print(f'  dog   (原始类别{RAW_DOG}): {cnt["dog"]} 张')
    print(f'  toy dog (原始类别{RAW_TOY_DOG}): {cnt["toy_dog"]} 张')
    print(f'  至少含 person/cat/dog 之一: {cnt["any"]} 张')
    for k, v in examples.items():
        print(f'    {k} 示例样本: {v}')


def stats_class_presence(data_root):
    """统计 37 类分别出现在多少张图像中（类别平衡情况）。

    遍历 sunrgbd_trainval/seg_label/*.png（37 类原始标注）。
    """
    seg_dir = os.path.join(data_root, 'sunrgbd_trainval', 'seg_label')
    official_dir = os.path.join(data_root, 'OFFICIAL_SUNRGBD')
    names37, _ = load_class_names(official_dir)
    files = sorted(f for f in os.listdir(seg_dir) if f.endswith('.png'))
    counts = np.zeros(38, dtype=int)  # index 1~37
    for k, f in enumerate(files):
        seg = cv2.imread(os.path.join(seg_dir, f), cv2.IMREAD_UNCHANGED)
        if seg is None:
            continue
        for c in np.unique(seg):
            if 1 <= int(c) <= 37:
                counts[int(c)] += 1
        if (k + 1) % 2000 == 0:
            print(f'  类别统计进度: {k+1}/{len(files)}')
    print(f'\n== 37 类分别出现的图像数（共 {len(files)} 张，类别平衡参考）==')
    for c in range(1, 38):
        print(f'  {c:02d} {names37[c-1]:<16s}: {counts[c]:5d} 张'
              f' ({counts[c]/max(len(files),1):5.1%})')
    return counts


def parse_args():
    ap = argparse.ArgumentParser(description='可视化 SUN RGB-D（语义分割）')
    ap.add_argument('--data-root', default='data/sunrgbd')
    ap.add_argument('--split', choices=['train', 'val', 'both'],
                    default='both')
    ap.add_argument('--num', type=int, default=5,
                    help='每个划分可视化前 N 张，-1 表示全部')
    ap.add_argument('--random', action='store_true',
                    help='从每个划分随机抽 --num 张（可复现，配 --seed）')
    ap.add_argument('--total', type=int, default=None,
                    help='跨 train+val 随机抽取 total 张可视化（覆盖 --split/--num）')
    ap.add_argument('--seed', type=int, default=2026, help='随机种子')
    ap.add_argument('--alpha', type=float, default=0.5,
                    help='语义图叠加到原图的比例，默认 0.5')
    ap.add_argument('--out', default='work_dirs/sunrgbd_vis',
                    help='输出文件夹，默认 work_dirs/sunrgbd_vis')
    ap.add_argument('--stats', action='store_true',
                    help='只统计 person/cat/dog 图片数量（不可视化）')
    ap.add_argument('--class-stats', action='store_true',
                    help='可视化结束后统计 37 类分别出现在多少张图中')
    return ap.parse_args()


def main():
    args = parse_args()
    data_root = args.data_root
    official_dir = os.path.join(data_root, 'OFFICIAL_SUNRGBD')

    if args.stats:
        stats(data_root, official_dir)
        return

    train_ids, val_ids, _, _ = check_dataset(data_root)

    if args.total:
        rng = random.Random(args.seed)
        combined = sorted(train_ids + val_ids)
        rng.shuffle(combined)
        sel = combined[:args.total]
        print(f'\n== 可视化随机 {len(sel)} 张（跨 train+val，seed={args.seed}） ==')
        visualize(data_root, sel, 'random', official_dir, args.out, len(sel),
                  args.alpha)
    else:
        splits = (['train', 'val'] if args.split == 'both'
                  else [args.split])
        for sp in splits:
            ids = train_ids if sp == 'train' else val_ids
            if args.random:
                rng = random.Random(args.seed)
                ids = list(ids)
                rng.shuffle(ids)
            print(f'\n== 可视化 {sp} ==')
            visualize(data_root, ids, sp, official_dir, args.out, args.num,
                      args.alpha)

    # ---- 脚本结束：打印 train/val 数量与比例 ----
    n_all = len(train_ids) + len(val_ids)
    print('\n== 数据集划分（train/val 数量与比例） ==')
    print(f'  train: {len(train_ids)} 张 ({len(train_ids)/n_all:.1%})')
    print(f'  val:   {len(val_ids)} 张 ({len(val_ids)/n_all:.1%})')
    print(f'  train:val = {len(train_ids)}:{len(val_ids)} ≈ 8:2')

    if args.class_stats:
        stats_class_presence(data_root)


if __name__ == '__main__':
    main()
