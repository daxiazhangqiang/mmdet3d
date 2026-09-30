# ------------------------------------------------------------------------
# 检查 COCO person/dog/cat 动态障碍物语义分割数据管线并可视化
#
# 功能：
#   1. 构建 COCODynamicDataset + 与 SUNRGBD 一致的数据管线
#      （LoadRGBImage -> LoadSegAnnotations(COCO id -> 14 类映射) ->
#       ResizeSeg(640x384, keep_ratio=True, seg_map_size=160x96) ->
#       PackRGBSegInputs）。
#   2. train / val 各随机取 num 张（默认 50），可视化：
#      原图 / 14 类彩色分割图（255=ignore 黑色）/ 叠加图。
#   3. 打印抽样图片中出现的类别（person=11 / dog=12 / cat=13）统计，
#      用于确认 COCO->SUNRGBD 映射正确。
#   4. 输出目录额外保存 14 类图例（颜色与 SUNRGBD 一致）。
#
# 用法::
#     python projects/BEVOCC/tools/check_cocodynamic_pipeline.py \
#         --out work_dirs/check_cocodynamic_pipeline --num 50
# ------------------------------------------------------------------------
import argparse
import os
import random

import cv2
import numpy as np
import torch
from mmengine.dataset import DefaultSampler, pseudo_collate
from mmengine.registry import DefaultScope
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from mmdet3d.registry import DATASETS

import projects.BEVOCC.seg  # noqa: F401  注册数据集/变换

_FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def _load_font(size):
    if os.path.exists(_FONT):
        try:
            return ImageFont.truetype(_FONT, size)
        except Exception:  # noqa: BLE001
            pass
    return ImageFont.load_default()


def draw_legend(out_path):
    """绘制 14 类图例（颜色来自 SUNRGBDSegDataset.METAINFO.palette）。"""
    from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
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
    title = 'COCO dynamic (person/dog/cat) -> SUNRGBD 14-class'
    sub = 'class_id -- class_name (255 = ignore, 只训练 person=11/dog=12/cat=13)'
    img_w = max(int(col_w * n_cols + gap + 2 * pad),
                int(title_font.getlength(title) + 2 * pad))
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

# 与 SUNRGBD 训练一致的管线
_pipeline = [
    dict(type='LoadRGBImage'),
    dict(type='LoadSegAnnotations'),
    dict(type='ResizeSeg', size=(640, 384), keep_ratio=True,
         seg_map_size=(160, 96)),
    dict(type='PackRGBSegInputs', keys=['img']),
]


def get_colors_bgr():
    """SUNRGBD 14 类 palette（RGB->BGR）。"""
    from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
    palette = SUNRGBDSegDataset.METAINFO['palette']
    return np.array([[c[2], c[1], c[0]] for c in palette], dtype=np.uint8)


def colorize14(seg, colors_bgr):
    """14 类 label map -> BGR 彩色图（255=ignore 黑色）。"""
    out = np.zeros((*seg.shape, 3), dtype=np.uint8)
    valid = (seg >= 0) & (seg < len(colors_bgr))
    out[valid] = colors_bgr[seg[valid]]
    return out


def build_dataloader(ann_file, batch_size, shuffle, seed=2026):
    ds = DATASETS.build(dict(
        type='COCODynamicDataset',
        data_root='data/coco',
        ann_file=ann_file,
        data_prefix=dict(img=''),
        pipeline=_pipeline,
        test_mode=not shuffle))
    if hasattr(ds, 'full_init'):
        ds.full_init()
    sampler = DefaultSampler(dataset=ds, shuffle=shuffle, seed=seed)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                        collate_fn=pseudo_collate, num_workers=0,
                        persistent_workers=False)
    return loader, ds


def run_check(loader, ds, out_dir, split, num, colors_bgr, rng):
    os.makedirs(out_dir, exist_ok=True)
    total = len(ds)
    n = min(num, total)
    idxs = rng.sample(range(total), n)
    print(f'\n== 检查 {split}（共 {total} 张，随机取 {n} 张） ==')
    class_counter = {11: 0, 12: 0, 13: 0}  # person/dog/cat
    seen = set()
    for j, i in enumerate(idxs):
        info = ds.get_data_info(i)
        sample = ds.prepare_data(i)  # 与训练一致的管线处理
        if sample is None:
            continue
        img = sample['inputs']['img']
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).numpy()
        seg = sample['data_samples'].gt_seg_map.numpy().astype(np.int64)
        uniq = np.unique(seg)
        for c in class_counter:
            if c in uniq:
                class_counter[c] += 1
        seen |= {int(c) for c in uniq}
        tag = f'{split}_{j}_idx{info["sample_idx"]}'
        img_u8 = img.astype(np.uint8)
        seg_col = colorize14(seg, colors_bgr)
        cv2.imwrite(os.path.join(out_dir, f'{tag}.jpg'), img_u8)
        cv2.imwrite(os.path.join(out_dir, f'{tag}_seg.png'), seg_col)
        seg_big = cv2.resize(seg.astype(np.uint8), (img.shape[1], img.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(out_dir, f'{tag}_overlay.png'),
                    cv2.addWeighted(img_u8, 0.5,
                                    colorize14(seg_big, colors_bgr), 0.5, 0))
        print(f'  [{j}] idx={info["sample_idx"]} '
              f'img={tuple(img.shape)} seg={tuple(seg.shape)} 类别={sorted(uniq)}')
    print(f'  {split} 类别出现次数(person=11/dog=12/cat=13): {class_counter}')
    print(f'  {split} 出现的映射后类别: {sorted(seen)}')


def main():
    ap = argparse.ArgumentParser(description='检查 COCO dynamic 分割管线')
    ap.add_argument('--out', default='work_dirs/check_cocodynamic_pipeline')
    ap.add_argument('--num', type=int, default=50)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    DefaultScope.get_instance('check_cocodynamic', scope_name='mmdet3d')
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    colors_bgr = get_colors_bgr()

    # 图例
    draw_legend(os.path.join(args.out, 'legend_14class.png'))

    # train
    train_loader, train_ds = build_dataloader(
        'coco_dynamic_infos.json', batch_size=2, shuffle=True, seed=args.seed)
    run_check(train_loader, train_ds, args.out, 'train', args.num, colors_bgr,
              rng)

    print(f'\n检查输出目录: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
