# ------------------------------------------------------------------------
# 检查 OccScanNet 2D BEV OCC 真值：随机 N 帧，投影到图像 + 俯视 BEV
#
# 功能：
#   1. 从 bevocc_infos.json 随机取 N 帧。
#   2. *_bev.png        : 俯视 BEV 彩色图（60x60，旋转到"相机前方朝上"）。
#  3. *_bevocc.png     : BEV OCC 格投影到图像（语义格->获胜体素高度；
#                        empty 格->地面 z=0 小暗点；unknown 跳过）。
#  4. *_3docc.png      : 原始 3D OCC 语义体素投影到图像（对比用）。
#  5. legend.png       : 12 类颜色-语义图例（与 3D OCC 可视化一致）。
#
# 用法::
#     python projects/BEVOCC/tools/check_bevocc_gt.py --num 10
# ------------------------------------------------------------------------
import argparse
import json
import os
import random

import cv2
import numpy as np

from projects.BEVOCC.tools.datasets_processor.visualize_occscannet_gt import ISO12_RGB, \
    COLOR_UNKNOWN_RGB, draw_legend, build_voxels, project_to_pixels, \
    make_overlay as make_3docc_overlay
from projects.BEVOCC.tools.datasets_processor.prepare_occscannet_bev import bev_from_target, \
    VX, Z0, NY, NX

# BEV 格 (iy, ix) -> 世界坐标（需加 voxel_origin）
_GRID_X = (np.arange(NX) * VX + VX / 2.0)[None, :]   # (1, NX)
_GRID_Y = (np.arange(NY) * VX + VX / 2.0)[:, None]   # (NY, 1)


def bev_to_bgr(bev):
    """BEV 标签(60,60) -> BGR 彩色图（0 白, 1~11 类色, 255 灰）。"""
    out = np.zeros((*bev.shape, 3), dtype=np.uint8)
    empty = bev == 0
    out[empty] = (255, 255, 255)  # empty -> 白
    sem = (bev >= 1) & (bev <= 11)
    out[sem] = ISO12_RGB[bev[sem]][:, ::-1]
    unk = bev == 255
    out[unk] = COLOR_UNKNOWN_RGB[::-1]
    return out


def rotate_forward(img, cam_pose):
    """把 [Y,X] BEV 旋转到"相机前方朝上"（相机前向投影到图像上方）。

    注意：旋转会在四角产生纯黑(0,0,0)留白，这只是可视化边框（非任何 label），
    标注 PNG（bev_label/*.png 60x60 未旋转）里不存在这些像素。
    """
    f = np.asarray(cam_pose, dtype=np.float64)[:3, 2]
    ang = np.degrees(np.arctan2(f[0], f[1])) + 180.0
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def make_overlay(img, bev, win_z, cam_pose, intrinsic, voxel_origin, radius=4):
    """BEV 格投影到图像叠加。返回 overlay。"""
    overlay = img.copy()
    H, W = overlay.shape[:2]
    inv = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64))
    K = np.asarray(intrinsic, dtype=np.float64)[:3, :3]
    ox = np.asarray(voxel_origin, dtype=np.float64)

    # 语义格：投影到获胜体素高度
    sem = (bev >= 1) & (bev <= 11)
    ys, xs = np.where(sem)
    for iy, ix in zip(ys, xs):
        z = win_z[iy, ix]
        if not np.isfinite(z):
            continue
        w = np.array([ox[0] + _GRID_X[0, ix], ox[1] + _GRID_Y[iy, 0], ox[2] + z])
        c = inv[:3, :3] @ w + inv[:3, 3]
        if c[2] <= 0:
            continue
        p = K @ c
        p = p / p[2]
        u, v = int(round(p[0])), int(round(p[1]))
        if 0 <= u < W and 0 <= v < H:
            col = tuple(int(x) for x in ISO12_RGB[bev[iy, ix]][::-1])
            cv2.circle(overlay, (u, v), radius, col, -1)

    # empty 格：投影到地面 z=0，小暗点
    emp = bev == 0
    ys, xs = np.where(emp)
    for iy, ix in zip(ys, xs):
        w = np.array([ox[0] + _GRID_X[0, ix], ox[1] + _GRID_Y[iy, 0], ox[2]])
        c = inv[:3, :3] @ w + inv[:3, 3]
        if c[2] <= 0:
            continue
        p = K @ c
        p = p / p[2]
        u, v = int(round(p[0])), int(round(p[1]))
        if 0 <= u < W and 0 <= v < H:
            cv2.circle(overlay, (u, v), max(1, radius - 2), (60, 60, 60), -1)
    return overlay


def main():
    ap = argparse.ArgumentParser(description='检查 OccScanNet BEV OCC 真值')
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--infos', default='bevocc_infos.json')
    ap.add_argument('--out', default='work_dirs/bevocc_gt_vis')
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--split', default='train')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--radius', type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    draw_legend(os.path.join(args.out, 'legend.png'))

    infos = json.load(open(os.path.join(args.data_root, args.infos)))
    dl = [e for e in infos['data_list'] if e['split'] == args.split]
    print(f'索引共 {len(infos["data_list"])} 帧, {args.split} 取 '
          f'{min(args.num, len(dl))} 帧')
    rng = random.Random(args.seed)
    chosen = rng.sample(dl, min(args.num, len(dl)))

    import pickle
    for e in chosen:
        scene, frame = e['scene'], e['frame']
        tag = f'{scene}_{frame}'
        img = cv2.imread(os.path.join(args.data_root, e['img_path']))
        if img is None:
            print(f'[跳过] 无图像 {e["img_path"]}')
            continue
        bev = cv2.imread(os.path.join(args.data_root, e['bev_path']),
                         cv2.IMREAD_UNCHANGED)
        # 重新塌缩拿获胜体素高度（只读 pkl，N 帧开销可忽略）
        pkl = os.path.join(args.data_root, 'gathered_data', scene,
                           frame + '.pkl')
        with open(pkl, 'rb') as f:
            d = pickle.load(f)
        _, win_z = bev_from_target(d['target_1_4'], e['height_thr'])

        # 俯视 BEV（前方朝上）
        p1 = os.path.join(args.out, tag + '_bev.png')
        cv2.imwrite(p1, rotate_forward(bev_to_bgr(bev), e['cam_pose']))

        # BEV OCC 投影到图像
        ov = make_overlay(img, bev, win_z, e['cam_pose'], e['intrinsic'],
                          e['voxel_origin'], args.radius)
        p2 = os.path.join(args.out, tag + '_bevocc.png')
        cv2.imwrite(p2, ov)

        # 3D OCC 投影到图像（复用 visualize_occscannet_gt 的投影）
        H, W = img.shape[:2]
        world, lbl = build_voxels(d['target_1_4'])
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
