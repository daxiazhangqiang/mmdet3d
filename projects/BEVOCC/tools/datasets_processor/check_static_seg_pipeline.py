# ------------------------------------------------------------------------
# 检查静态障碍物 train_dataloader 数据管线（SUNRGBD / ADE20K / scannet_frames）
#
# 用途：dataext config 的 train_dataloader 是 BalanceConcatDataset(5 源)。本脚本
#   锁定其中 3 个静态源（SUNRGBD/ADE20K/ScanNetFrames，都激活 head0 静态 10 类），
#   每个源从 concat 全局索引抽 N 张，取 **数据管线最终输出**（即真正喂给模型的
#   img + gt_seg_map，而非原始路径图）：
#     - img     : (3,384,640) letterbox，内容左上、pad 0
#     - gt_seg_map : (96,160)=1/4，pad 255(ignore)
#   每张输出**三栏并排**（从左到右：img | GT 上色 | img+GT 叠加），img 直接显示
#   管线图（可见 colorjitter/flip 效果），GT 栏核类别映射，叠加栏核 resize/pad/对齐。
#
# 用法::
#     python projects/BEVOCC/tools/check_static_seg_pipeline.py \
#         --config projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py \
#         --num 100 \
#         --out zhangqiang/static_seg_pipeline_check
# ------------------------------------------------------------------------
import argparse
import os
import os.path as osp

import cv2
import numpy as np
import torch

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.utils import mkdir_or_exist

from mmdet3d.registry import DATASETS

import projects.BEVOCC.seg  # noqa: F401  注册数据集/变换

STATIC_TYPES = ('SUNRGBDSegDataset', 'ADE20KSegDataset',
                'ScanNetFramesSegDataset')
IGNORE = 255
ALPHA = 0.55

# 静态 11 类配色/类名：统一取自 SUNRGBDSegDataset.METAINFO 前 11 项，
# 与 test.py / inference.py 完全同源，避免颜色漂移。
# （hanging 粉；others 白——与 ignore 灰区分。）
from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset  # noqa: F401
_STATIC_NAMES = tuple(SUNRGBDSegDataset.METAINFO['classes'][:11])
_PALETTE = list(SUNRGBDSegDataset.METAINFO['palette'][:11])


def parse_args():
    ap = argparse.ArgumentParser(description='检查静态障碍物 train 管线输出')
    ap.add_argument(
        '--config',
        default='projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py')
    ap.add_argument('--num', type=int, default=100, help='每个静态源抽 N 张')
    ap.add_argument(
        '--out', default='zhangqiang/check_train_pipeline/check_static_seg',
        help='输出文件夹')
    return ap.parse_args()


def _colorize(labels, palette, ignore=255, ignore_color=(110, 110, 110)):
    """标签图(H,W) -> (H,W,3) BGR。ignore 用中性灰(便于看 pad/未映射区)。"""
    H, W = labels.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    ign = labels == ignore
    for c, col in enumerate(palette):
        m = (labels == c) & (~ign)
        if m.any():
            out[m] = np.asarray(col, dtype=np.uint8)[::-1]
    out[ign] = np.asarray(ignore_color, dtype=np.uint8)[::-1]
    return out


def _overlay(img, color):
    return cv2.addWeighted(img, 1 - ALPHA, color, ALPHA, 0)


def _to_bgr_img(t):
    """packed img tensor -> (H,W,3) uint8 BGR。"""
    img = t.permute(1, 2, 0).cpu().numpy()
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(img, 0, 255)
    return np.ascontiguousarray(img.astype(np.uint8))


def _canvas(img, gt_color, ovl, gap=0):
    """三栏并排（每栏宽=img宽，无分隔时总宽=img宽*3）：img | GT 上色 | img+GT。"""
    ih, iw = img.shape[:2]
    canvas = np.full((ih, iw * 3 + gap * 2, 3), 220, dtype=np.uint8)
    canvas[:, :iw] = img
    canvas[:, iw + gap:2 * iw + gap] = gt_color
    canvas[:, 2 * iw + 2 * gap:3 * iw + 2 * gap] = ovl
    return canvas


def render_legend(out_dir):
    items = list(zip(_STATIC_NAMES, _PALETTE))
    n = len(items)
    sw, sh, pad, gap = 76, 30, 16, 14
    font = cv2.FONT_HERSHEY_SIMPLEX
    W = pad * 2 + (sw + gap) * n
    H = pad * 2 + sh + 30
    leg = np.full((H, W, 3), 235, dtype=np.uint8)
    cv2.putText(leg, 'Static Seg (10 classes)  [grey=ignore255]', (pad, pad + 20),
                font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    x = pad
    for i, (nm, col) in enumerate(items):
        y0 = pad + 26
        cv2.rectangle(leg, (x, y0), (x + sw, y0 + sh),
                      tuple(int(v) for v in col)[::-1], -1)
        cv2.rectangle(leg, (x, y0), (x + sw, y0 + sh), (0, 0, 0), 1)  # 白块描边
        cv2.putText(leg, f'{i:02d} {nm}', (x, y0 + sh + 16), font, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        x += sw + gap
    cv2.imwrite(osp.join(out_dir, 'legend_static.png'), leg)


def main():
    args = parse_args()
    DefaultScope.get_instance('check_static_seg', scope_name='mmdet3d')
    cfg = Config.fromfile(args.config)
    mkdir_or_exist(args.out)

    print('[check] 构建 train_dataloader 的 BalanceConcatDataset ...')
    concat = DATASETS.build(cfg.train_dataloader.dataset)
    subs = concat.datasets
    cums = [0] + list(concat.cumulative_sizes)
    print(f'[check] concat 总长(含repeat): {len(concat)}')
    flags = list(zip(concat.dataset_flag['dataset_flag'],
                     concat.dataset_flag['dataset_name']))
    print('[check] 源顺序/flags:', flags)

    render_legend(args.out)

    total = 0
    for ds_idx, sub in enumerate(subs):
        if sub.__class__.__name__ not in STATIC_TYPES:
            continue
        start, end = cums[ds_idx], cums[ds_idx + 1]
        n = min(args.num, end - start)
        picks = np.linspace(start, end - 1, n).astype(int)
        short = sub.__class__.__name__.replace('SegDataset', '').replace(
            '20K', '20K')
        saved = 0
        for gidx in picks:
            sample = concat[int(gidx)]
            ds = sample['data_samples']
            img = _to_bgr_img(sample['inputs']['img'])
            gt = ds.gt_seg_map.numpy().astype(np.int64)
            ih, iw = img.shape[:2]
            if gt.shape[:2] != (ih, iw):
                gt_big = cv2.resize(gt.astype(np.uint8), (iw, ih),
                                    interpolation=cv2.INTER_NEAREST)
            else:
                gt_big = gt
            gt_color = _colorize(gt_big, _PALETTE, ignore=IGNORE)
            ovl = _overlay(img, gt_color)
            canvas = _canvas(img, gt_color, ovl)
            sidx = ds.metainfo.get('sample_idx', gidx)
            name = f'{short}_{ds_idx}_{saved:03d}_gidx{gidx}_idx{sidx}.png'
            cv2.imwrite(osp.join(args.out, name), canvas)
            saved += 1
            total += 1
        # 抽样打印几行的类别分布，便于快速核对映射
        uniq = []
        for gidx in picks[:5]:
            ds = concat[int(gidx)]['data_samples']
            uniq.append(sorted(np.unique(ds.gt_seg_map.numpy()).tolist()))
        print(f'[check] {short} 保存 {saved} 张；抽查类别集: {uniq}')
    print(f'[check] 完成，共 {total} 张 -> {osp.abspath(args.out)}')


if __name__ == '__main__':
    main()
