# ------------------------------------------------------------------------
# 检查 SUN RGB-D 14 类语义分割数据管线（batch 内一致性 + 可视化）
#
# 功能：
#   1. 读取 config，构建 train / val dataloader（batch_size=2，pseudo_collate，
#      与训练完全一致）。
#   2. train / val 各随机取 num 张（batch_size=2，即 num//2 个 batch），
#      逐 batch 可视化每张图：
#         管线输出图像 + 14 类分割 GT + 叠加图（GT 上采样到图像尺寸）。
#   3. 打印每个 batch 内两张图的尺寸/类别，用于发现 batch 内不一致问题。
#   4. 输出目录额外保存一张 14 类图例（颜色来自
#      SUNRGBDSegDataset.METAINFO.palette）。
#
# 用法::
#     python projects/BEVOCC/tools/check_sunrgbd_pipeline.py \
#         --config projects/BEVOCC/configs/sunrgbd_seg_384x640.py \
#         --out work_dirs/check_sunrgbd_pipeline --num 50
# ------------------------------------------------------------------------
import argparse
import os

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import DefaultSampler, pseudo_collate
from mmengine.registry import DefaultScope
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from mmdet3d.registry import DATASETS

import projects.BEVOCC.seg  # noqa: F401  注册数据集/变换等


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
_FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def _load_font(size):
    if os.path.exists(_FONT):
        try:
            return ImageFont.truetype(_FONT, size)
        except Exception:  # noqa: BLE001
            pass
    return ImageFont.load_default()


def build_dataloader(ds_cfg, batch_size, shuffle, seed=2026):
    """按训练一致的方式构建 DataLoader（pseudo_collate）。"""
    ds = DATASETS.build(ds_cfg)
    if hasattr(ds, 'full_init'):
        ds.full_init()
    sampler = DefaultSampler(dataset=ds, shuffle=shuffle, seed=seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=pseudo_collate,
        num_workers=0,
        persistent_workers=False)
    return loader, ds


def get_meta_colors_bgr():
    """从 SUNRGBDSegDataset.METAINFO 取 14 类 palette（RGB->BGR）。"""
    from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
    palette = SUNRGBDSegDataset.METAINFO['palette']
    colors = np.array([[c[2], c[1], c[0]] for c in palette], dtype=np.uint8)
    return colors


def colorize14(seg, colors_bgr):
    """14 类 label map -> BGR 彩色图（255=ignore 黑色）。"""
    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
    valid = (seg >= 0) & (seg < len(colors_bgr))
    out[valid] = colors_bgr[seg[valid]]
    return out


def draw_legend(out_path):
    """绘制 14 类图例（颜色来自 METAINFO.palette，黑色为 255=ignore）。"""
    from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
    # 追加 255 号：ignore（黑色，不参与训练）
    names = ['ignore'] + list(SUNRGBDSegDataset.METAINFO['classes'])
    ids = [255] + list(range(len(SUNRGBDSegDataset.METAINFO['classes'])))
    palette = [(0, 0, 0)] + [
        tuple(c) for c in SUNRGBDSegDataset.METAINFO['palette']
    ]
    n = len(names)
    n_cols = 2
    n_rows = (n + n_cols - 1) // n_cols
    sw, sh, row_h, pad, gap, tg = 76, 30, 46, 20, 48, 12
    font = _load_font(20)
    title_font = _load_font(32)
    sub_font = _load_font(17)
    texts = [f'{cid:02d}  {name}' for cid, name in zip(ids, names)]
    max_w = max(
        font.getlength(t) if hasattr(font, 'getlength') else 100 for t in texts)
    col_w = pad + sw + tg + max_w + pad
    title = 'SUN RGB-D 14-class Segmentation Legend'
    sub = 'class_id -- class_name -- palette color (255 = ignore)'
    img_w = max(n_cols * col_w + gap + 2 * pad,
                font.getlength(title) if hasattr(font, 'getlength') else 0,
                0)
    img_w = max(int(img_w), int(title_font.getlength(title) + 2 * pad))
    rows_top = 16 + 40 + 8 + 24 + 16
    img_h = rows_top + n_rows * row_h + 20
    img = Image.new('RGB', (int(img_w), int(img_h)), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 16), title, fill=(20, 20, 20), font=title_font)
    draw.text((pad, 16 + 40 + 8), sub, fill=(90, 90, 90), font=sub_font)
    for idx, (cid, name, color) in enumerate(zip(ids, names, palette)):
        col = idx // n_rows
        row = idx % n_rows
        x = pad + col * (col_w + gap)
        y = rows_top + row * row_h + (row_h - sh) // 2
        draw.rectangle([x, y, x + sw, y + sh], fill=tuple(color),
                       outline=(0, 0, 0), width=1)
        draw.text((x + sw + tg, y + 2), f'{cid:02d}  {name}',
                  fill=(20, 20, 20), font=font)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    print(f'图例已保存: {out_path}')


def visualize_sample(img_bgr, seg, out_prefix, colors_bgr, alpha=0.5):
    """保存原图 / 分割图 / 叠加图（seg 上采样到图像尺寸做叠加）。"""
    img = img_bgr.astype(np.uint8)
    seg_col = colorize14(seg, colors_bgr)
    cv2.imwrite(f'{out_prefix}.jpg', img)
    cv2.imwrite(f'{out_prefix}_seg.png', seg_col)
    seg_big = cv2.resize(seg.astype(np.uint8), (img.shape[1], img.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    seg_col_big = colorize14(seg_big, colors_bgr)
    cv2.imwrite(f'{out_prefix}_overlay.png',
                cv2.addWeighted(img, 1.0 - alpha, seg_col_big, alpha, 0))


def run_check(loader, ds, out_dir, split, num, colors_bgr):
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n== 检查 {split}（batch_size=2，随机 {num} 张） ==')
    count = 0
    batch_id = 0
    for batch in loader:
        if count >= num:
            break
        # pseudo_collate 不堆叠：inputs['img'] 是 list[(C,H,W)]；也可能被堆叠为 (B,C,H,W)
        imgs = batch['inputs']['img']
        if isinstance(imgs, torch.Tensor):
            imgs = list(torch.unbind(imgs, dim=0))
        data_samples = batch['data_samples']
        if not isinstance(data_samples, (list, tuple)):
            data_samples = [data_samples]
        B = len(imgs)
        print(f'  batch {batch_id}: {B} 张, img 每张 '
              f'{tuple(imgs[0].shape)} ({imgs[0].dtype})')
        for i in range(B):
            if count >= num:
                break
            img = imgs[i].permute(1, 2, 0).numpy()
            ds_obj = data_samples[i]
            seg = ds_obj.gt_seg_map.numpy().astype(np.int64)
            tag = f'{split}_b{batch_id}_s{i}_idx{ds_obj.sample_idx}'
            visualize_sample(img, seg, os.path.join(out_dir, tag),
                             colors_bgr)
            uniq = np.unique(seg).tolist()
            print(f'    [{i}] idx={ds_obj.sample_idx} '
                  f'img={tuple(img.shape)} seg={tuple(seg.shape)} '
                  f'类别={uniq}')
            count += 1
        batch_id += 1
    print(f'  {split} 完成：共 {count} 张')


def parse_args():
    ap = argparse.ArgumentParser(description='检查 SUNRGBD 分割数据管线')
    ap.add_argument('--config', default='projects/BEVOCC/configs/sunrgbd_seg_384x640.py')
    ap.add_argument('--out', default='work_dirs/check_sunrgbd_pipeline')
    ap.add_argument('--num', type=int, default=50, help='每个划分随机取 N 张')
    return ap.parse_args()


def main():
    args = parse_args()
    DefaultScope.get_instance('check', scope_name='mmdet3d')
    cfg = Config.fromfile(args.config)
    os.makedirs(args.out, exist_ok=True)
    colors_bgr = get_meta_colors_bgr()

    # 图例（14 类，颜色来自 METAINFO）
    draw_legend(os.path.join(args.out, 'legend_14class.png'))

    # train dataloader（batch_size=2）
    train_loader, train_ds = build_dataloader(
        cfg.train_dataloader.dataset, batch_size=2, shuffle=True)
    print(f'train 数据集长度: {len(train_ds)}')
    run_check(train_loader, train_ds, args.out, 'train', args.num, colors_bgr)

    # val dataloader（batch_size=2）
    val_loader, val_ds = build_dataloader(
        cfg.val_dataloader.dataset, batch_size=2, shuffle=True)
    print(f'val 数据集长度: {len(val_ds)}')
    run_check(val_loader, val_ds, args.out, 'val', args.num, colors_bgr)

    print(f'\n检查输出目录: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
