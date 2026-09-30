# ------------------------------------------------------------------------
# BEVOCC/seg 多任务 · 真实相机视频帧 推理可视化（sepheads 版）
#
# 用法::
#     python projects/BEVOCC/tools/infer_video_frames.py \
#         --config projects/BEVOCC/configs/bevocc_seg_sepheads_b32_24e_dataext.py \
#         --checkpoint work_dirs/bevocc_seg_sepheads_b32_24e_dataext/epoch_20.pth \
#         --input-dir zhangqiang/bevocc_video_frames \
#         --cams zhangqiang/camera_intrincs_extrincs/onnx_input.json \
#         --out zhangqiang/bevocc_video_out_24e
#
# 对每帧输出三张（后缀 static/dynamic/bevocc，布局按用户确认）：
#   {帧名}_static.png   : [静态分割色图] | [静态叠加到原图]       （左单独，右叠加）
#   {帧名}_dynamic.png  : [动态分割色图] | [动态叠加到原图]
#   {帧名}_bevocc.png   : [BEV俯视色图(方形边长≈图高)] | [BEV格投影叠加到原图]
# 图例 3 张（legend_static/dynamic/bevocc.png）。
#
# 相机（onnx_input.json）换算：
#   cam2img   = K_canvas_640x384（本输入已是 640x384 canvas，无再缩放）
#   lidar2cam = inv(T_cam2ego)（ego/车身系 -> 相机；ego 为 z 向上的地平面系）
# 模型 BEVOCC 头只需 cam2img/lidar2cam/pad_shape/img_shape 生成 3D 位置编码；
# 可视化投影按训练口径 project_bev_to_img（格->ego(z=0)->相机）。
# ------------------------------------------------------------------------
import argparse
import glob
import json
import os
import os.path as osp

import cv2
import numpy as np
import torch

import mmcv
from mmengine.config import Config
from mmengine.utils import mkdir_or_exist

from mmdet3d.structures import Det3DDataSample

from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
from projects.BEVOCC.bevocc.dataset import BEVOCCScanNetDataset
from projects.BEVOCC.tools.inference import (build_model, colorize,
                                              make_legend, letterbox_resize)

# ---------------- 配色（与训练/评测一套） ----------------
# 静态 10 类：floor..others（0~9）
STATIC_PALETTE = list(SUNRGBDSegDataset.METAINFO['palette'])
STATIC_NAMES = list(SUNRGBDSegDataset.METAINFO['classes'])
# 动态 4 类：0=背景 1=person 2=cat 3=dog
DYN_NAMES = ('background', 'person', 'cat', 'dog')
DYN_PALETTE = [(60, 60, 60), (235, 220, 0), (0, 220, 150), (222, 184, 135)]
# BEV（11 类，含 unknown）
BEV_PALETTE = list(BEVOCCScanNetDataset.METAINFO['palette'])
BEV_NAMES = list(BEVOCCScanNetDataset.METAINFO['classes'])
while len(BEV_PALETTE) < 11:
    BEV_PALETTE.append((180, 180, 180))  # 兜底补 unknown 灰
    BEV_NAMES.append('unknown')
IGNORE = 255
ALPHA = 0.55


def project_bev_to_img(bev, img, cam2img, lidar2cam, voxel_origin,
                       voxel_size, palette, z=0.0, skip=(0,)):
    """BEV 格 -> 图像投影（与 check_dyn_bev_pipeline 同口径）。

    格(iy,ix) ego 坐标 = ((ix+0.5)*vs, (iy+0.5)*vs, z-vo[2])；
    lidar2img = cam2img @ lidar2cam[:3]。cam2img 与 img 同尺度。
    skip：不画出的类别（如 floor 大面铺点、unknown 自由区），避免地面被糊满。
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
            if c == 255 or c in skip:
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


def parse_args():
    ap = argparse.ArgumentParser(description='BEVOCC/seg 真实相机视频帧推理可视化')
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--input-dir', default='zhangqiang/bevocc_video_frames')
    ap.add_argument('--cams',
                    default='zhangqiang/camera_intrincs_extrincs/onnx_input.json')
    ap.add_argument('--out', default='zhangqiang/bevocc_video_out')
    ap.add_argument('--img-size', nargs=2, type=int, default=[640, 384])
    ap.add_argument('--voxel-size', type=float, default=0.075,
                    help='BEV 格物理尺寸(米)，与训练 voxel_size 一致')
    ap.add_argument('--voxel-origin-z', type=float, default=-0.0,
                    help='投影地面在 box 系高度偏移 vo[2]（z=0 地面时 ez=-vo[2]）')
    ap.add_argument('--max-frames', type=int, default=0,
                    help='>0 时只处理前 N 帧（快速试布局）')
    ap.add_argument('--device', default='cuda')
    return ap.parse_args()


def load_cam(cams_path):
    d = json.load(open(cams_path))
    K = np.asarray(d['K_canvas_640x384'], np.float64)      # 3x3
    T_cam2ego = np.asarray(d['T_cam2ego'], np.float64)      # 4x4
    lidar2cam = np.linalg.inv(T_cam2ego)                    # ego->cam
    return K, lidar2cam


def main():
    args = parse_args()
    W, H = args.img_size
    cfg = Config.fromfile(args.config)
    mkdir_or_exist(args.out)
    print('[infer] build model + load ckpt ...')
    model = build_model(cfg, args.checkpoint, args.device)
    K, lidar2cam = load_cam(args.cams)
    print('[infer] K=\n', K, '\nlidar2cam(ego->cam)=\n', lidar2cam)

    # 图例
    cv2.imwrite(osp.join(args.out, 'legend_static.png'),
                make_legend(STATIC_PALETTE, STATIC_NAMES, None, None,
                            title=f'Static Seg ({len(STATIC_NAMES)} cls)'))
    cv2.imwrite(osp.join(args.out, 'legend_dynamic.png'),
                make_legend(DYN_PALETTE, DYN_NAMES, None, None,
                            title='Dynamic Seg (4 cls)'))
    cv2.imwrite(osp.join(args.out, 'legend_bevocc.png'),
                make_legend(BEV_PALETTE[:11], BEV_NAMES[:11], None, None,
                            title=f'BEV Occupancy ({len(BEV_NAMES[:11])} cls)'))

    exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
    files = sorted({p for e in exts
                    for p in glob.glob(osp.join(args.input_dir, e))})
    if args.max_frames:
        files = files[:args.max_frames]
    print(f'[infer] 帧数={len(files)}')

    for n, p in enumerate(files):
        name = osp.splitext(osp.basename(p))[0]
        img = mmcv.imread(p)  # BGR
        if img is None:
            print(f'  !! 读取失败 {p}')
            continue
        ori_h, ori_w = img.shape[:2]
        # 已是 640x384 canvas 时 letterbox 恒等；否则保比 pad 到 (W,H)
        img_in, sf, (nw, nh), (pt, pl) = letterbox_resize(img, (W, H))
        ds = Det3DDataSample()
        ds.set_metainfo({
            'ori_shape': (ori_h, ori_w),
            'img_shape': (H, W),
            'cam2img': [K.copy()],
            'lidar2cam': [lidar2cam.copy()],
            'scale_factor': np.array([sf, sf, sf, sf], np.float32),
            'box_type_3d': 'LiDAR',
        })
        t = torch.from_numpy(img_in.transpose(2, 0, 1)).float()
        data = {'inputs': {'img': [t]}, 'data_samples': [ds]}
        data = model.data_preprocessor(data, False)
        inputs = data['inputs']
        samples = data['data_samples']
        feats = model.extract_feat(inputs)

        seg_maps = {}   # 0 静态 / 1 动态
        bev_map = None
        for head in model.bbox_heads:
            if hasattr(head, 'seg_level'):      # RGBSegHead（无 meta 依赖）
                preds = head.forward(feats)['seg_preds']   # (1,C,h,w)
                seg_maps[head.num_classes] = preds[0].argmax(0).cpu().numpy()
            else:                                # BEVOCCHead（需 meta 规整）
                # predict 内部经 _get_img_metas 规整 img_shape 并算 lidar2img
                head.predict(feats, samples)
                bev_map = samples[0].pred_bev_occ.long().cpu().numpy()  # (64,64)
        seg_static = seg_maps[10]   # (96,160)
        seg_dynamic = seg_maps[4]   # (96,160)

        # ---- seg 还原到原图(640x384)：内容区左上，无 pad 则整幅 ----
        def to_ori(m96):
            m640 = cv2.resize(m96.astype(np.uint8), (W, H),
                              interpolation=cv2.INTER_NEAREST)
            if (nw, nh) != (W, H):
                m640 = m640[0:nh, 0:nw]
            return cv2.resize(m640, (ori_w, ori_h),
                              interpolation=cv2.INTER_NEAREST)
        s_ori = to_ori(seg_static)
        d_ori = to_ori(seg_dynamic)

        def color_ori(m, pal):
            return cv2.resize(colorize(m, pal, ignore=IGNORE,
                                       ignore_color=(40, 40, 40)),
                              (ori_w, ori_h), interpolation=cv2.INTER_NEAREST)

        # ---- static：左单独分割图 | 右叠加 ----
        static_pure = color_ori(s_ori, STATIC_PALETTE)
        static_ovl = cv2.addWeighted(img, 1 - ALPHA, static_pure, ALPHA, 0)
        static_canvas = np.hstack([static_pure, static_ovl])
        cv2.imwrite(osp.join(args.out, f'{name}_static.png'), static_canvas)

        # ---- dynamic：左单独(4类含背景) | 右叠加(只上色 person/cat/dog) ----
        dyn_pure = color_ori(d_ori, DYN_PALETTE)
        dyn_col = np.zeros_like(img)
        for c in (1, 2, 3):
            m = d_ori == c
            if m.any():
                dyn_col[m] = np.asarray(DYN_PALETTE[c])[::-1]
        dyn_ovl = cv2.addWeighted(img, 1 - ALPHA, dyn_col, ALPHA, 0)
        dyn_canvas = np.hstack([dyn_pure, dyn_ovl])
        cv2.imwrite(osp.join(args.out, f'{name}_dynamic.png'), dyn_canvas)

        # ---- bevocc：左 BEV 俯视色图(方形,边长=图高) | 右投影叠加 ----
        bev_col = colorize(bev_map, BEV_PALETTE, ignore=IGNORE,
                           ignore_color=(30, 30, 30))
        bev_sq = cv2.resize(bev_col, (ori_h, ori_h),
                            interpolation=cv2.INTER_NEAREST)  # (H,H)
        # 投影：cam2img 用 K（与 640x384 canvas 同尺度；若原图非 640 则缩 K）
        Kd = K.astype(np.float64).copy()
        if (ori_w, ori_h) != (W, H):
            Kd[0] *= ori_w / W
            Kd[1] *= ori_h / H
        bev_proj = project_bev_to_img(
            bev_map, img, Kd, lidar2cam,
            voxel_origin=[0.0, 0.0, args.voxel_origin_z],
            voxel_size=args.voxel_size, palette=BEV_PALETTE, z=0.0,
            skip=(0, 10))   # 0=floor 自由地面, 10=unknown 未观测 -> 不铺点
        # 障碍类的名字/颜色提示：画到叠加图的点
        proj_cols = sorted({int(c) for c in bev_map.ravel()
                            if int(c) not in (0, 10, 255)})
        # 左方形高=原图高，右侧投影与原图同尺寸；canvas 顶部对齐
        Hh = max(bev_sq.shape[0], bev_proj.shape[0])
        canvas = np.full((Hh, bev_sq.shape[1] + 6 + bev_proj.shape[1], 3),
                         230, np.uint8)
        canvas[:bev_sq.shape[0], :bev_sq.shape[1]] = bev_sq
        canvas[:bev_proj.shape[0], bev_sq.shape[1] + 6:] = bev_proj
        cv2.imwrite(osp.join(args.out, f'{name}_bevocc.png'), canvas)
        print(f'  [{n+1}/{len(files)}] {name}: static/dynamic/bevocc 已存')

    print(f'[infer] 完成，输出到 {args.out}')


if __name__ == '__main__':
    main()
