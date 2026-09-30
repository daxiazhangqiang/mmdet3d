# ------------------------------------------------------------------------
# 从重生成的 3D voxel [64,64,32] 生成 2D BEV 占用标注（室内导航用）
#
# 核心目的：近地面 2D 占用语义地图（可通行 / 障碍 / 未知）
#
# 高度过滤:
#   - 只考虑"体素下表面 z < H"(默认 2.0m) 的体素；2m 以上的障碍物被过滤。
#
# Z 向坍塌规则（每列 Y,X，用户定义）:
#   1. 多数投票：语义类(1~11)中高频类主导（同一高度大概率同类/图像特征最多）
#   2. floor(2) 与 empty(0) 本质都是可通行区域；empty 易因障碍物矮而主导，
#      因此 empty 不参与投票、被忽略——只有整列"全部都是 empty"时才坍塌为 empty
#   3. 若同一列同时有"障碍物语义 + unknown"：当 unknown 比例(占整列票数)
#      不显著高于障碍物(阈值 unk_thr=0.5，即 unknown < 50% 整列)时，
#      优先采用障碍物语义(语义类多数投票)，保证不丢障碍物；
#      unknown >= 50% 则该列判 unknown
#   - 列中无任何语义(1~11)且非全空 -> unknown(255)
#
# 输出:
#   bev_label_v2/{scene}/{frame}.png  (64x64 uint8: 0 empty, 1~11 语义,
#                                      255 unknown)
#   bevocc_v2_infos.json 索引
#
# 语义含义（训练用）:
#   0 empty / 2 floor  -> 可通行
#   1,3~11 (ceiling,wall,window,chair,bed,sofa,table,tvs,furn,objs) -> 障碍
#   255 unknown        -> 忽略(不参与交叉熵)
#
# 用法::
#     python projects/BEVOCC/tools/prepare_bev_v2.py \
#         --data-root /home/zhangqiang/datasets/OccScanNet --height 2.0
#     # 小样本: --limit 50 --num-workers 2
# ------------------------------------------------------------------------
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

Z0 = -0.05        # 网格 Z 原点（来自重生成脚本）

# 标准占用塌缩：障碍类（不含 floor=2 与 empty=0）
OBSTACLE_CLASSES = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
# 深度图 / 图像尺寸（本数据集：depth 480x640, RGB 1296x968）
DEPTH_H, DEPTH_W = 480, 640
RGB_H, RGB_W = 968, 1296


def bev_from_target_v2(target, voxel_size, z0=Z0, height=2.0, unk_thr=0.5,
                       empty_evidence=False, observed_only=False, frustum=None):
    """3D OCC (Y,X,Z) -> BEV (Y,X) 标签 + 获胜体素世界高度 Z。

    返回:
        bev   : (Y,X) uint8，0/1~11/255
        win_z : (Y,X) float，语义格=获胜类体素平均世界高度(m)；empty 格=0；
                unknown 格=nan

    empty_evidence=True : empty 作"非 unknown 证据"，无语义列中
        empty>unknown 判 empty(可通行)。
    observed_only=True  : 只统计"视锥内可见"体素的票（需传 frustum）。
        非可见体素(视锥外->255)不参与投票，避免把整列 unknown 占比抬高
        导致障碍/可通行被 255 淹没。
    """
    t = np.asarray(target).astype(np.int64)
    NY, NX, NZ = t.shape
    z_bottom = z0 + np.arange(NZ) * voxel_size
    zok = z_bottom < height
    t = t[:, :, zok]
    if observed_only and frustum is not None:
        prz = np.asarray(frustum).astype(bool)[:, :, zok]
    else:
        prz = np.ones(t.shape, dtype=bool)

    te = np.where(prz, t, -1)   # -1: 非可见，不计票
    counts = np.stack([(te == c).sum(2) for c in range(1, 12)], 0)  # (11,Y,X)
    sem_sum = counts.sum(0)
    empty_sum = (te == 0).sum(2)
    unk_sum = (te == 255).sum(2)
    T = prz.sum(2)              # 每列参与投票的体素数
    T_safe = np.where(T > 0, T, 1)

    bev = np.full((NY, NX), 255, np.uint8)
    win_z = np.full((NY, NX), np.nan, dtype=np.float64)
    if T.max() == 0:
        return bev, win_z

    all_empty = (T > 0) & (empty_sum == T)   # 规则2: 整列(可见层)全空
    has_sem = sem_sum > 0
    unknown_wins = (unk_sum / T_safe) >= unk_thr   # 规则3
    dom = counts.argmax(0) + 1

    bev[all_empty] = 0
    empty_cells = all_empty.copy()
    if empty_evidence:
        empty_wins = (~has_sem) & (empty_sum > unk_sum) & (T > 0)
        bev[empty_wins] = 0
        empty_cells |= empty_wins
    obstacle = has_sem & (~unknown_wins)
    bev[obstacle] = dom[obstacle]

    # 获胜语义类平均世界高度（只统计参与投票的体素）
    z_center = z_bottom[zok] + voxel_size / 2.0
    for c in range(1, 12):
        m = (te == c)
        cnt = m.sum(2)
        mask = obstacle & (dom == c) & (cnt > 0)
        win_z[mask] = (z_center[None, None, :] * m).sum(2)[mask] / cnt[mask]
    win_z[empty_cells] = 0.0
    return bev, win_z


def depth_visible_mask(target_shape, voxel_origin, cam_pose, intrinsic, depth,
                       voxel_size, tol=0.2):
    """深度遮挡可见性：体素中心投影到深度图，仅当相机深度 <= 深度图+容差 可见。

    墙后/被遮挡体素的相机深度 > 深度图（近处表面）-> 判不可见 -> unknown。
    深度图尺寸与 RGB 不同（480x640 vs 1296x968），按比例缩放采样。
    """
    NY, NX, NZ = target_shape
    iy, ix, iz = np.indices((NY, NX, NZ))
    cl = np.stack([(ix + 0.5) * voxel_size, (iy + 0.5) * voxel_size,
                   (iz + 0.5) * voxel_size], -1).reshape(-1, 3)
    w = cl + np.asarray(voxel_origin, np.float64).reshape(1, 3)
    inv = np.linalg.inv(np.asarray(cam_pose, np.float64))
    cam = (inv[:3, :3] @ w.T + inv[:3, 3:]).T
    K = np.asarray(intrinsic, np.float64)[:3, :3]
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u, v = pix[:, 0], pix[:, 1]
    in_img = ((u >= 0) & (u < RGB_W) & (v >= 0) & (v < RGB_H)
              & (cam[:, 2] > 0))
    dh, dw = depth.shape
    du = np.clip((u * (dw / RGB_W)).astype(np.int64), 0, dw - 1)
    dv = np.clip((v * (dh / RGB_H)).astype(np.int64), 0, dh - 1)
    d_gt = np.asarray(depth, np.float64)[dv, du]
    visible = in_img & (d_gt > 0) & (cam[:, 2] <= d_gt + tol)
    return visible.reshape(NY, NX, NZ)


def bev_collapse_occ(target, voxel_size, z0, visible_mask, height=2.0):
    """标准 3D OCC -> BEV 占用语义塌缩（深度可见 mask 版）。

    每列(Y,X)（只统计可见体素，下表面 z < height）：
      - 有可见障碍体素(1,3~11)   -> 障碍，类=障碍多数投票
      - 无障砌 且 有可见自由(0/2) -> 可通行：有 floor(2) 则 2，否则 0
      - 无任何可见体素（视锥外/被墙挡/深度无效）-> unknown(255)

    返回 bev (Y,X) uint8。
    """
    t = np.asarray(target).astype(np.int64)
    NY, NX, NZ = t.shape
    z_bottom = z0 + np.arange(NZ) * voxel_size
    zok = z_bottom < height
    t = t[:, :, zok]
    vis = np.asarray(visible_mask).astype(bool)[:, :, zok]
    tv = np.where(vis, t, -1)
    ob_counts = np.stack([(tv == c).sum(2) for c in OBSTACLE_CLASSES], 0)
    has_ob = ob_counts.sum(0) > 0
    dom = np.array(OBSTACLE_CLASSES)[ob_counts.argmax(0)]
    has_floor = (tv == 2).any(2)
    has_free = ((tv == 0) | (tv == 2)).any(2)
    has_vis = vis.any(2)
    bev = np.full((NY, NX), 255, np.uint8)
    bev[has_ob] = dom[has_ob]
    free_cells = has_vis & (~has_ob) & has_free
    bev[free_cells & has_floor] = 2
    bev[free_cells & (~has_floor)] = 0
    return bev


def process_one(task):
    """进程池 worker：读 v2 pkl -> 坍塌 -> 存 BEV PNG，返回索引条目。"""
    (pkl_path, out_dir, height, split, empty_evidence, observed_only, unk_thr,
     depth_visible, depth_tol, data_root) = task
    import pickle
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    scene = os.path.basename(os.path.dirname(pkl_path))
    frame = os.path.basename(pkl_path)[:-4]
    voxel_size = float(d.get('voxel_size', 0.075))
    if depth_visible:
        dep = np.array(Image.open(os.path.join(
            data_root, f'posed_images/{scene}/{frame}.png')).convert('I;16'))
        dep = dep / 1000.0
        vis = depth_visible_mask(
            (64, 64, 32), d['voxel_origin'], d['cam_pose'], d['intrinsic'],
            dep, voxel_size, tol=depth_tol)
        bev = bev_collapse_occ(d['target_1_4'], voxel_size, Z0, vis, height)
    else:
        frustum = None
        if observed_only:
            from projects.BEVOCC.tools.datasets_processor.regenerate_voxel_v2 import \
                compute_frustum, NY, NX, NZ
            iy, ix, iz = np.indices((NY, NX, NZ))
            cl = np.stack([(ix + 0.5) * 0.075, (iy + 0.5) * 0.075,
                           (iz + 0.5) * 0.075], -1).reshape(-1, 3)
            frustum = compute_frustum(
                cl, np.asarray(d['voxel_origin'], np.float64),
                np.asarray(d['cam_pose'], np.float64),
                np.asarray(d['intrinsic'], np.float64)).reshape(NY, NX, NZ)
        bev, _ = bev_from_target_v2(d['target_1_4'], voxel_size, Z0, height,
                                    unk_thr=unk_thr,
                                    empty_evidence=empty_evidence,
                                    observed_only=observed_only,
                                    frustum=frustum)
    out_abs = os.path.join(out_dir, scene, frame + '.png')
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    cv2.imwrite(out_abs, bev)  # uint8 灰度 PNG，值保留

    cp = np.asarray(d['cam_pose'], np.float64)
    entry = {
        'img_path': f'posed_images/{scene}/{frame}.jpg',
        'depth_path': f'posed_images/{scene}/{frame}.png',
        'bev_path': f'bev_label_v2/{scene}/{frame}.png',
        'split': split,
        'scene': scene,
        'frame': frame,
        'sample_idx': int(frame),
        'cam_pose': cp.tolist(),
        'cam2ego': np.asarray(d['cam2ego'], np.float64).tolist(),
        'intrinsic': np.asarray(d['intrinsic'], np.float64).tolist(),
        'voxel_origin': np.asarray(d['voxel_origin'],
                                    np.float64).tolist(),
        'voxel_size': voxel_size,
        'grid': [int(x) for x in d['grid']],
        'height_thr': height,
    }
    return entry


def main():
    ap = argparse.ArgumentParser(description='重生成 BEV OCC 标注(v2)')
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--pkl-dir', default='gathered_v2',
                    help='3D voxel pkl 子目录（v2）')
    ap.add_argument('--height', type=float, default=2.0,
                    help='只投影底表面低于该高度(m)的体素')
    ap.add_argument('--empty-evidence', action='store_true',
                    help='empty 作非unknown证据：无语义列中 empty>unknown '
                         '判 empty(可通行)')
    ap.add_argument('--observed-only', action='store_true',
                    help='只统计视锥内可见体素的票（避免视锥外255淹没整列）')
    ap.add_argument('--unk-thr', type=float, default=0.5,
                    help='unknown 判定阈值（占可见层票数比），默认 0.5')
    ap.add_argument('--depth-visible', action='store_true',
                    help='用深度图遮挡可见性 + 标准占用塌缩(障碍/可通行/unknown)')
    ap.add_argument('--depth-tol', type=float, default=0.2,
                    help='深度可见容差(m)，默认 0.2')
    ap.add_argument('--out-json', default='bevocc_v2_infos.json')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    gathered = os.path.join(args.data_root, args.pkl_dir)
    bev_dir = os.path.join(args.data_root, 'bev_label_v2')
    os.makedirs(bev_dir, exist_ok=True)

    tasks = []
    for split in ('train', 'val'):
        sub = os.path.join(args.data_root, f'{split}_subscenes.txt')
        with open(sub) as f:
            lines = [l.strip() for l in f if l.strip()]
        if args.limit and args.limit > 0:
            lines = lines[:args.limit]
        for rel in lines:
            # rel 形如 gathered_data/scene/frame.pkl -> gathered_v2/...
            rel_v2 = os.path.join(args.pkl_dir, *rel.split('/')[1:])
            tasks.append((os.path.join(args.data_root, rel_v2), bev_dir,
                          args.height, split, args.empty_evidence,
                          args.observed_only, args.unk_thr,
                          args.depth_visible, args.depth_tol, args.data_root))
        print(f'[{split}] 待处理 {len(lines)} 帧')

    print(f'开始生成 BEV v2（height={args.height}m, workers='
          f'{args.num_workers}）...')
    entries = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        for e in ex.map(process_one, tasks, chunksize=64):
            entries.append(e)
            done += 1
            if done % 2000 == 0:
                print(f'  已生成 {done}/{len(tasks)}')

    from collections import Counter
    cls_img = Counter()
    for e in entries:
        p = os.path.join(args.data_root, e['bev_path'])
        bev = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        for lb in np.unique(bev).tolist():
            cls_img[lb] += 1
    N = len(entries)
    print(f'\n总计 {N} 帧')
    for lb in sorted(cls_img):
        print(f'  label {lb:3d}: 出现于 {cls_img[lb]:7d} 帧 '
              f'({cls_img[lb]/N*100:5.1f}%)')

    out_json = os.path.join(args.data_root, args.out_json)
    if args.depth_visible:
        collapse = '深度遮挡可见 + 标准占用: 有可见障碍(1,3~11)->障碍多数; ' \
                   '无障碍且有可见自由(0/2)->可通行; 无可视体素->unknown'
    elif args.observed_only:
        collapse = ('视锥可见层投票: 语义多数(1~11) > unknown阈值(>=%.2f) > '
                    '整列全空->empty; empty不参与投票' % args.unk_thr)
    else:
        collapse = ('整列投票: 语义多数(1~11) > unknown阈值(>=%.2f) > '
                    '整列全空->empty' % args.unk_thr)
    meta = {
        'description': 'OccScanNet BEV OCC GT v2（室内导航）',
        'grid': [64, 64], 'voxel_size': 0.075, 'scene_size': [4.8, 4.8],
        'height_thr_m': args.height,
        'height_rule': '只投影体素下表面 z < height 的层',
        'collapse': collapse,
        'semantics': '0/2=可通行, 1,3~11=障碍, 255=unknown(训练ignore)',
    }
    with open(out_json, 'w') as f:
        json.dump({'meta': meta, 'data_list': entries}, f, indent=1)
    print(f'BEV 目录: {os.path.abspath(bev_dir)}')
    print(f'索引:    {os.path.abspath(out_json)}')


if __name__ == '__main__':
    main()
