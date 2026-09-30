# ------------------------------------------------------------------------
# 检查 动态障碍物(COCO) 与 BEVOCC(ScanNet BEV) 的 train_dataloader 管线输出
#
# 从 dataext config 的 train_dataloader (BalanceConcatDataset, 5 源) 中：
#   - COCODynamicDataset (flag1, 动态 head1)：抽 N 张，三栏 img|GT|img+GT
#     -> zhangqiang/check_train_pipeline/check_dynamic_seg
#   - BEVOCCScanNetDataset (flag2, BEV head2)：抽 N 张，三栏 img|BEV-GT|投影叠加
#     (BEV GT=64x64 上色方形图；叠加用相机内外参投影到管线图)
#     -> zhangqiang/check_train_pipeline/check_bevocc
# 所有面板均基于 **train 管线最终输出**（data_samples 的 GT + inputs 的 img），
# 不是原路径原图，用于核对送入模型前的管线是否正确（对齐/映射/pad/内参缩放）。
#
# 用法::
#     python projects/BEVOCC/tools/check_dyn_bev_pipeline.py \
#         --config projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py \
#         --num 100
# ------------------------------------------------------------------------
import argparse
import os.path as osp

import cv2
import numpy as np

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.utils import mkdir_or_exist

from mmdet3d.registry import DATASETS

import projects.BEVOCC.seg  # noqa: F401
import projects.BEVOCC.bevocc  # noqa: F401

from projects.BEVOCC.bevocc.bev_classes import (BEVOCC_CLASSES, BEVOCC_PALETTE,
                                                BEVOCC_UNKNOWN_COLOR)

DYN_NAMES = ('background', 'person', 'cat', 'dog')
DYN_PALETTE = [(60, 60, 60), (235, 220, 0), (0, 220, 150), (222, 184, 135)]
ALPHA = 0.55


def parse_args():
    ap = argparse.ArgumentParser(description='检查 动态/BEVOCC train 管线输出')
    ap.add_argument(
        '--config',
        default='projects/BEVOCC/configs/bevocc_seg_sepheads_b32_48e_dataext.py')
    ap.add_argument('--num', type=int, default=100, help='每个源抽 N 张')
    ap.add_argument(
        '--out-dyn', default='zhangqiang/check_train_pipeline/check_dynamic_seg')
    ap.add_argument(
        '--out-bev', default='zhangqiang/check_train_pipeline/check_bevocc')
    return ap.parse_args()


def _colorize(labels, palette, ignore=255, ignore_color=(110, 110, 110)):
    H, W = labels.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    ign = labels == ignore
    for c, col in enumerate(palette):
        if c >= len(palette):
            continue
        m = (labels == c) & (~ign)
        if m.any():
            out[m] = np.asarray(col, dtype=np.uint8)[::-1]
    out[ign] = np.asarray(ignore_color, dtype=np.uint8)[::-1]
    return out


def _overlay(img, color):
    return cv2.addWeighted(img, 1 - ALPHA, color, ALPHA, 0)


def _to_bgr_img(t):
    img = t.permute(1, 2, 0).cpu().numpy()
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(img, 0, 255)
    return np.ascontiguousarray(img.astype(np.uint8))


def _panel3(img, gt_color, ovl):
    ih, iw = img.shape[:2]
    canvas = np.full((ih, iw * 3, 3), 220, dtype=np.uint8)
    canvas[:, :iw] = img
    canvas[:, iw:2 * iw] = gt_color
    canvas[:, 2 * iw:3 * iw] = ovl
    return canvas


def project_bev_to_img(bev, img, cam2img, lidar2cam, voxel_origin, voxel_size,
                       palette, z=0.0):
    """BEV 格 -> 图像投影（与 check_bevocc_pipeline.project_bev_to_img 同实现）。

    BEV 格 (iy,ix) ego 坐标 = ((ix+0.5)*vs, (iy+0.5)*vs, z - voxel_origin[2])；
    lidar2img = cam2img @ lidar2cam；z 默认 0.0=地面。cam2img 应传**与 img
    同尺度**的内参（管线缩放后）。
    """
    lidar2img = np.asarray(cam2img, np.float64) @ np.asarray(
        lidar2cam, np.float64)[:3, :]
    vo = np.asarray(voxel_origin, np.float64)
    vs = float(voxel_size)
    ez = z - vo[2]
    drawn = img.copy()
    NY, NX = bev.shape
    for iy in range(NY):
        for ix in range(NX):
            c = int(bev[iy, ix])
            if c == 255:
                continue
            ex = (ix + 0.5) * vs
            ey = (iy + 0.5) * vs
            p = lidar2img @ np.array([ex, ey, ez, 1.0])
            if p[2] <= 0:
                continue
            u, v = int(p[0] / p[2]), int(p[1] / p[2])
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                col = palette[c] if c < len(palette) else (150, 150, 150)
                cv2.circle(drawn, (u, v), 2 if c == 0 else 3,
                           tuple(int(x) for x in col)[::-1], -1)
    return drawn


def main():
    args = parse_args()
    DefaultScope.get_instance('check_dyn_bev', scope_name='mmdet3d')
    cfg = Config.fromfile(args.config)
    mkdir_or_exist(args.out_dyn)
    mkdir_or_exist(args.out_bev)

    print('[check] 构建 train_dataloader 的 BalanceConcatDataset ...')
    concat = DATASETS.build(cfg.train_dataloader.dataset)
    subs = concat.datasets
    cums = [0] + list(concat.cumulative_sizes)

    # ---- 动态图例 ----
    leg = np.full((70, 620, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(leg, 'Dynamic Seg (4 cls: 0=bg,1=person,2=cat,3=dog)', (10, 26),
                font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    x = 10
    for i, (nm, col) in enumerate(zip(DYN_NAMES, DYN_PALETTE)):
        cv2.rectangle(leg, (x, 40), (x + 50, 60), col[::-1], -1)
        cv2.putText(leg, f'{i}:{nm}', (x + 55, 58), font, 0.5, (0, 0, 0), 1,
                    cv2.LINE_AA)
        x += 150
    cv2.imwrite(osp.join(args.out_dyn, 'legend_dynamic.png'), leg)

    # BEV palette（10 类 + unknown=10）
    bev_palette = list(BEVOCC_PALETTE) + [BEVOCC_UNKNOWN_COLOR]
    bev_names = list(BEVOCC_CLASSES) + ['unknown']

    dyn_total = bev_total = 0
    for ds_idx, sub in enumerate(subs):
        cls = sub.__class__.__name__
        if cls not in ('COCODynamicDataset', 'BEVOCCScanNetDataset'):
            continue
        start, end = cums[ds_idx], cums[ds_idx + 1]
        n = min(args.num, end - start)
        picks = np.linspace(start, end - 1, n).astype(int)

        if cls == 'COCODynamicDataset':
            short = 'COCO'
            out = args.out_dyn
            for gidx in picks:
                sample = concat[int(gidx)]
                dss = sample['data_samples']
                img = _to_bgr_img(sample['inputs']['img'])
                ih, iw = img.shape[:2]
                gt = dss.gt_seg_map.numpy().astype(np.int64)
                if gt.shape[:2] != (ih, iw):
                    gt_big = cv2.resize(gt.astype(np.uint8), (iw, ih),
                                        interpolation=cv2.INTER_NEAREST)
                else:
                    gt_big = gt
                gt_color = _colorize(gt_big, DYN_PALETTE, ignore=255)
                ovl = _overlay(img, gt_color)
                sidx = dss.metainfo.get('sample_idx', gidx)
                name = f'{short}_{ds_idx}_{dyn_total:03d}_gidx{gidx}_idx{sidx}.png'
                cv2.imwrite(osp.join(out, name),
                            _panel3(img, gt_color, ovl))
                dyn_total += 1
            print(f'[check] COCO 动态 保存 {n} 张（累计 {dyn_total}）')
        else:  # BEVOCCScanNetDataset
            short = 'BEV'
            out = args.out_bev
            for gidx in picks:
                sample = concat[int(gidx)]
                dss = sample['data_samples']
                img = _to_bgr_img(sample['inputs']['img'])  # (H,W,3)
                ih, iw = img.shape[:2]
                bev = dss.bev_occ.numpy().astype(np.int64)  # (64,64)
                mk = dss.metainfo
                cam2img = mk['cam2img'][0]
                lidar2cam = mk['lidar2cam'][0]
                vo = mk['voxel_origin']
                vs = mk['voxel_size']
                # 左：BEV 语义标注(64x64)上色放大为正方形(HxH)
                bev_color = _colorize(bev, bev_palette, ignore=255)
                bev_big = cv2.resize(bev_color, (ih, ih),
                                     interpolation=cv2.INTER_NEAREST)
                # 叠加：按缩放后内参投影到管线图
                ovl = project_bev_to_img(bev, img, cam2img, lidar2cam, vo, vs,
                                         bev_palette, z=0.0)
                # 三栏并排：img | BEV-GT(方形) | img+BEV 叠加
                canvas = np.full((ih, iw + ih + iw, 3), 220, dtype=np.uint8)
                canvas[:, :iw] = img
                canvas[:, iw:iw + ih] = bev_big
                canvas[:, iw + ih:] = ovl
                sidx = dss.metainfo.get('sample_idx', gidx)
                name = f'{short}_{ds_idx}_{bev_total:03d}_gidx{gidx}_idx{sidx}.png'
                cv2.imwrite(osp.join(out, name), canvas)
                bev_total += 1
            # BEV 图例
            leg = np.full((70, 1300, 3), 255, dtype=np.uint8)
            cv2.putText(leg, 'BEV occ (11 cls)', (10, 24), font, 0.6,
                        (0, 0, 0), 1, cv2.LINE_AA)
            x = 10
            for i, (nm, col) in enumerate(zip(bev_names, bev_palette)):
                cv2.rectangle(leg, (x, 36), (x + 46, 56), col[::-1], -1)
                cv2.putText(leg, f'{i}:{nm}', (x + 50, 54), font, 0.45,
                            (0, 0, 0), 1, cv2.LINE_AA)
                x += 118
            cv2.imwrite(osp.join(args.out_bev, 'legend_bev.png'), leg)
            print(f'[check] BEVOCC 保存 {n} 张（共 {bev_total}）')

    print(f'[check] 完成：动态 {dyn_total} 张 -> {osp.abspath(args.out_dyn)}；'
          f'BEVOCC {bev_total} 张 -> {osp.abspath(args.out_bev)}')


if __name__ == '__main__':
    main()
