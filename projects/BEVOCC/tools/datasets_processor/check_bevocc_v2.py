# ------------------------------------------------------------------------
# 检查 OccScanNet BEV OCC v2 真值：随机 N 帧可视化
#
# 功能（基于重生成的 3D voxel [64,64,32] / BEV [64,64]）：
#   1. 从 bevocc_v2_infos.json 随机取 N 帧。
#   2. *_bev.png      : 俯视 BEV 彩色图（64x64，旋转到"相机前方朝上"）。
#   3. *_bevocc.png   : BEV OCC 格投影到图像（语义格->获胜体素高度；
#                       empty 格->地面 z=0 小暗点；unknown 跳过）。
#   4. *_3docc.png    : 原始 3D OCC 语义体素投影到图像（对比用）。
#   5. legend.png     : 12 类颜色-语义图例。
#
# 用法::
#     python projects/BEVOCC/tools/check_bevocc_v2.py \
#         --data-root /home/zhangqiang/datasets/OccScanNet --num 50
# ------------------------------------------------------------------------
import argparse
import json
import os
import pickle
import random

import cv2
import numpy as np
from PIL import Image

from projects.BEVOCC.tools.datasets_processor.visualize_occscannet_gt import ISO12_RGB, \
    COLOR_UNKNOWN_RGB, draw_legend, build_voxels, project_to_pixels, \
    make_overlay as make_3docc_overlay
from projects.BEVOCC.tools.datasets_processor.prepare_bev_v2 import bev_from_target_v2, \
    bev_collapse_occ, depth_visible_mask, Z0


def bev_to_bgr(bev):
    """BEV 标签(64,64) -> BGR 彩色图（0 白, 1~11 类色, 255 灰）。"""
    out = np.zeros((*bev.shape, 3), dtype=np.uint8)
    out[bev == 0] = (255, 255, 255)  # empty -> 白
    sem = (bev >= 1) & (bev <= 11)
    out[sem] = ISO12_RGB[bev[sem]][:, ::-1]
    out[bev == 255] = COLOR_UNKNOWN_RGB[::-1]
    return out


def rotate_forward(img, cam_pose):
    """把 [Y,X] BEV 旋转到"相机前方朝上"（可视化；黑边仅为旋转留白）。"""
    f = np.asarray(cam_pose, dtype=np.float64)[:3, 2]
    ang = np.degrees(np.arctan2(f[0], f[1])) + 180.0
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def make_overlay(img, bev, cam_pose, intrinsic, voxel_origin, voxel_size,
                 radius=3, proj_z=0.0):
    """BEV 格投影到图像叠加：所有格统一投影到 Z=proj_z 平面（默认地面 Z=0）。

    每个 BEV 格(64x64)取中心 XY（=voxel_origin + (ix+0.5, iy+0.5)*voxel_size），
    Z 固定为 proj_z（世界坐标，默认 0.0=地面），用内外参投影到图像，
    按类别着色：语义(1~11)=类色、empty(0)=白、unknown(255)=灰。
    近处格覆盖远处格（按深度由远到近绘制）。
    """
    overlay = img.copy()
    H, W = overlay.shape[:2]
    inv = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64))
    K = np.asarray(intrinsic, dtype=np.float64)[:3, :3]
    ox = np.asarray(voxel_origin, dtype=np.float64)
    NY, NX = bev.shape

    # 所有格中心：XY = voxel_origin + (ix+0.5, iy+0.5)*voxel_size；Z = proj_z
    gx = np.arange(NX) * voxel_size + voxel_size / 2.0   # (NX,)
    gy = np.arange(NY) * voxel_size + voxel_size / 2.0   # (NY,)
    gyy, gxx = np.meshgrid(gy, gx, indexing='ij')         # (NY,NX)
    pts = np.stack([ox[0] + gxx.ravel(), ox[1] + gyy.ravel(),
                    np.full(gxx.size, proj_z)], -1)      # (N,3) world
    cam = (inv[:3, :3] @ pts.T + inv[:3, 3:]).T
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u = np.round(pix[:, 0]).astype(int)
    v = np.round(pix[:, 1]).astype(int)
    valid = ((u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam[:, 2] > 0))
    idx = np.where(valid)[0]

    # 近处覆盖远处：按距离由远到近画
    order = idx[np.argsort(cam[idx, 2])]
    for j in order[::-1]:
        iy, ix = divmod(int(j), NX)
        lb = int(bev[iy, ix])
        if lb == 0:
            color = (255, 255, 255)        # empty 白
        elif 1 <= lb <= 11:
            c = ISO12_RGB[lb]
            color = (int(c[2]), int(c[1]), int(c[0]))   # 类色
        elif lb == 255:
            color = (90, 90, 90)           # unknown 灰
        else:
            continue
        cv2.circle(overlay, (int(u[j]), int(v[j])), radius, color, -1)
    return overlay


def main():
    ap = argparse.ArgumentParser(description='检查 OccScanNet BEV OCC v2 真值')
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--infos', default='bevocc_v2_infos.json')
    ap.add_argument('--out', default='work_dirs/bevocc_v2_vis')
    ap.add_argument('--num', type=int, default=50)
    ap.add_argument('--split', default='train')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--radius', type=int, default=3)
    ap.add_argument('--frame', default=None,
                    help='只处理指定帧，如 scene0318_00_00016 或 '
                         'scene0318_00/00016（忽略随机）')
    ap.add_argument('--empty-evidence', action='store_true',
                    help='用 empty_evidence 规则重算 BEV（需与生成时一致）')
    ap.add_argument('--observed-only', action='store_true',
                    help='只统计视锥内可见体素投票（需与生成时一致）')
    ap.add_argument('--unk-thr', type=float, default=0.5,
                    help='unknown 判定阈值（占可见层票数比），默认 0.5')
    ap.add_argument('--depth-visible', action='store_true',
                    help='用深度遮挡可见性 + 标准占用塌缩(需与生成时一致)')
    ap.add_argument('--depth-tol', type=float, default=0.2,
                    help='深度可见容差(m)，默认 0.2')
    ap.add_argument('--proj-z', type=float, default=0.0,
                    help='BEV 格投影平面世界 Z(m)，默认 0.0=地面')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    draw_legend(os.path.join(args.out, 'legend.png'))

    infos = json.load(open(os.path.join(args.data_root, args.infos)))
    dl = [e for e in infos['data_list'] if e['split'] == args.split]
    if args.frame:
        if '/' in args.frame:
            sc, fr = args.frame.split('/')
        else:
            parts = args.frame.split('_')
            sc = '_'.join(parts[:2])
            fr = '_'.join(parts[2:])
        cand = [e for e in dl if e['scene'] == sc and e['frame'] == fr]
        chosen = cand[:1]
        print(f'指定帧: {sc}/{fr} -> {len(chosen)} 条')
    else:
        print(f'索引共 {len(infos["data_list"])} 帧, {args.split} 取 '
              f'{min(args.num, len(dl))} 帧')
        rng = random.Random(args.seed)
        chosen = rng.sample(dl, min(args.num, len(dl)))

    for e in chosen:
        scene, frame = e['scene'], e['frame']
        tag = f'{scene}_{frame}'
        img = cv2.imread(os.path.join(args.data_root, e['img_path']))
        if img is None:
            print(f'[跳过] 无图像 {e["img_path"]}')
            continue
        bev = cv2.imread(os.path.join(args.data_root, e['bev_path']),
                         cv2.IMREAD_UNCHANGED)
        # 重新坍塌拿获胜体素高度（只读 v2 pkl，N 帧开销可忽略）
        pkl = os.path.join(args.data_root, 'gathered_v2', scene,
                           frame + '.pkl')
        with open(pkl, 'rb') as f:
            d = pickle.load(f)
        vs = float(d.get('voxel_size', 0.075))
        if args.depth_visible:
            dep = np.array(Image.open(os.path.join(
                args.data_root, e['depth_path'])).convert('I;16')) / 1000.0
            vis = depth_visible_mask(
                (64, 64, 32), d['voxel_origin'], d['cam_pose'],
                d['intrinsic'], dep, vs, tol=args.depth_tol)
            bev = bev_collapse_occ(d['target_1_4'], vs, Z0, vis,
                                   height=e['height_thr'])
        elif args.empty_evidence or args.observed_only:
            # 用新规则重算 BEV（与生成时一致）
            frustum = None
            if args.observed_only:
                from projects.BEVOCC.tools.datasets_processor.regenerate_voxel_v2 import \
                    compute_frustum, NY, NX, NZ
                iy, ix, iz = np.indices((NY, NX, NZ))
                cl = np.stack([(ix + 0.5) * vs, (iy + 0.5) * vs,
                               (iz + 0.5) * vs], -1).reshape(-1, 3)
                frustum = compute_frustum(
                    cl, np.asarray(d['voxel_origin'], np.float64),
                    np.asarray(d['cam_pose'], np.float64),
                    np.asarray(d['intrinsic'], np.float64)).reshape(NY, NX, NZ)
            bev, win_z = bev_from_target_v2(
                d['target_1_4'], vs, height=e['height_thr'],
                unk_thr=args.unk_thr,
                empty_evidence=args.empty_evidence,
                observed_only=args.observed_only, frustum=frustum)
        else:
            _, win_z = bev_from_target_v2(d['target_1_4'], vs,
                                          height=e['height_thr'],
                                          unk_thr=args.unk_thr)

        # 俯视 BEV（前方朝上）
        p1 = os.path.join(args.out, tag + '_bev.png')
        cv2.imwrite(p1, rotate_forward(bev_to_bgr(bev), e['cam_pose']))

        # BEV OCC 投影到图像：全部格投影到 Z=proj_z（地面）平面
        ov = make_overlay(img, bev, e['cam_pose'], e['intrinsic'],
                          e['voxel_origin'], vs, args.radius, args.proj_z)
        p2 = os.path.join(args.out, tag + '_bevocc.png')
        cv2.imwrite(p2, ov)

        # 3D OCC 投影到图像（对比）
        H, W = img.shape[:2]
        world, lbl = build_voxels(d['target_1_4'], vs)
        u, v, depth, valid = project_to_pixels(
            world, np.asarray(e['voxel_origin']), np.asarray(e['cam_pose']),
            np.asarray(e['intrinsic']), W, H)
        ov3d = make_3docc_overlay(img, u, v, depth, lbl, valid,
                                  show_unknown=False, radius=args.radius)
        p3 = os.path.join(args.out, tag + '_3docc.png')
        cv2.imwrite(p3, ov3d)

        from collections import Counter
        cnt = Counter(bev.reshape(-1).tolist())
        print(f'{tag}: BEV类别={dict(cnt)}')
        print(f'  -> {os.path.basename(p1)}, {os.path.basename(p2)}, '
              f'{os.path.basename(p3)}')

    print(f'\n输出目录: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
