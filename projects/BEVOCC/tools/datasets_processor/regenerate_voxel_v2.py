# ------------------------------------------------------------------------
# 重生成 3D voxel 标注：新网格 [64,64,32] + 新标注规则 + cam2ego
#
# 新网格（用户需求）:
#   - shape (64,64,32)=[Y,X,Z]，voxel_size=0.075 (4.8/64=0.075, 2.4/32=0.075)
#   - 物理范围 4.8x4.8x2.4 m；XY 与 ISO 作者一致（相机前方 3.4m 为中心），
#     Z 方向比作者矮(去掉天花板)，Z 原点仍 -0.05（地板下余量）
#   - 注意: 新网格 XY 原点 == 旧网格 XY 原点（两者物理 XY box 相同）
#
# 新标注规则（用户需求）:
#   - 视锥外(投影不进图像)的 3D voxel 统一为 255 (unknown)
#   - 视锥内：保留作者 target_1_4 的标注（0=empty, 1~11=语义, 255=unknown）
#     （作者"房间内视锥外→强制0"的白区，现在全部变成 255）
#
# cam2ego（用户需求）:
#   ego 系 = voxel box 坐标系（原点 voxel_origin，轴与世界坐标轴对齐）
#   cam2ego = [[R_cw, t_cw - voxel_origin], [0,0,0,1]]  (4x4)
#
# 输出到 --out-dir（默认 gathered_v2/）：
#   gathered_v2/{scene}/{frame}.pkl 包含:
#     img/depth_gt  (本地相对路径), cam_pose, intrinsic,
#     voxel_origin  (新网格 min 角点), cam2ego,
#     target_1_4    (uint8 [64,64,32])
#   regen_v2_infos.json 索引（含 cam_pose/cam2ego/intrinsic/voxel_origin）
#
# 用法::
#     python projects/BEVOCC/tools/regenerate_voxel_v2.py \
#         --data-root /home/zhangqiang/datasets/OccScanNet
#     # 小样本验证: --limit 30 --num-workers 2
# ------------------------------------------------------------------------
import argparse
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# ---- 新网格参数 ----
VX = 0.075            # 体素边长 (m)，XY 与 Z 一致
NY = NX = 64          # 水平格数
NZ = 32               # Z 格数
Z0 = -0.05            # Z 原点（地板下余量）
SCENE_SIZE = (4.8, 4.8, 2.4)
IMG_W, IMG_H = 1296, 968

# ---- 旧网格参数（读取自旧 pkl / generate_gt.py）----
VX_OLD = 0.08
OLD_SHAPE = (60, 60, 36)


def compute_frustum(world_local, voxel_origin, cam_pose, intrinsic):
    """voxel 中心(world 局部) -> 是否可投影到图像(视锥内)。

    返回 (NY,NX,NZ) bool：投影落在 [0,W)x[0,H) 且位于相机前方(z_cam>0)。
    """
    w = world_local + np.asarray(voxel_origin, np.float64).reshape(1, 3)
    inv = np.linalg.inv(np.asarray(cam_pose, np.float64))
    cam = (inv[:3, :3] @ w.T + inv[:3, 3:]).T
    K = np.asarray(intrinsic, np.float64)[:3, :3]
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u, v = pix[:, 0], pix[:, 1]
    return ((u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
            & (cam[:, 2] > 0))


def process_one(task):
    """进程池 worker：读旧 pkl -> 重采样到新网格 + 新规则 -> 存新 pkl。"""
    src_path, out_dir, split = task
    with open(src_path, 'rb') as f:
        d = pickle.load(f)
    scene = os.path.basename(os.path.dirname(src_path))
    frame = os.path.basename(src_path)[:-4]

    old = np.asarray(d['target_1_4']).reshape(OLD_SHAPE).astype(np.int64)
    old_origin = np.asarray(d['voxel_origin'], np.float64)

    # --- 新网格原点（XY 与旧一致；Z 固定 -0.05）---
    new_origin = np.array([old_origin[0], old_origin[1], Z0], np.float64)

    # --- 新网格体素中心（world 局部坐标）---
    iy, ix, iz = np.indices((NY, NX, NZ))
    c_local = np.stack([
        (ix + 0.5) * VX, (iy + 0.5) * VX, (iz + 0.5) * VX
    ], -1).reshape(-1, 3)  # (N, 3) [X, Y, Z]

    # --- 从旧网格重采样（旧 cell 包含新中心）---
    rel = c_local + (new_origin - old_origin).reshape(1, 3)  # 相对旧原点
    oix = np.clip((rel[:, 0] / VX_OLD).astype(np.int64), 0, OLD_SHAPE[1] - 1)
    oiy = np.clip((rel[:, 1] / VX_OLD).astype(np.int64), 0, OLD_SHAPE[0] - 1)
    oiz = np.clip((rel[:, 2] / VX_OLD).astype(np.int64), 0, OLD_SHAPE[2] - 1)
    old_label = old[oiy, oix, oiz]  # (N,)

    # --- 视锥 mask ---
    frustum = compute_frustum(c_local, new_origin, d['cam_pose'],
                              d['intrinsic'])

    # --- 新规则: 视锥外 -> 255，视锥内 -> 保留作者标注 ---
    new_label = np.where(frustum, old_label, 255).astype(np.uint8)
    target = new_label.reshape(NY, NX, NZ)

    # --- cam2ego: ego = voxel box 系(原点 voxel_origin, 轴与世界对齐) ---
    cp = np.asarray(d['cam_pose'], np.float64)
    cam2ego = np.eye(4, dtype=np.float64)
    cam2ego[:3, :3] = cp[:3, :3]
    cam2ego[:3, 3] = cp[:3, 3] - new_origin

    # --- 输出 ---
    out_abs = os.path.join(out_dir, scene, frame + '.pkl')
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with open(out_abs, 'wb') as f:
        pickle.dump({
            'img': f'posed_images/{scene}/{frame}.jpg',
            'depth_gt': f'posed_images/{scene}/{frame}.png',
            'cam_pose': cp,
            'intrinsic': np.asarray(d['intrinsic'], np.float64),
            'voxel_origin': tuple(new_origin.tolist()),
            'cam2ego': cam2ego,
            'target_1_4': target,
            'voxel_size': VX,
            'grid': [NY, NX, NZ],
            'split': split,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    entry = {
        'scene': scene, 'frame': frame, 'split': split,
        'img_path': f'posed_images/{scene}/{frame}.jpg',
        'depth_path': f'posed_images/{scene}/{frame}.png',
        'pkl_path': f'gathered_v2/{scene}/{frame}.pkl',
        'voxel_size': VX, 'grid': [NY, NX, NZ],
        'voxel_origin': tuple(new_origin.tolist()),
        'cam_pose': cp.tolist(),
        'cam2ego': cam2ego.tolist(),
        'intrinsic': np.asarray(d['intrinsic'], np.float64).tolist(),
    }
    return entry


def main():
    ap = argparse.ArgumentParser(description='重生成 3D voxel [64,64,32] 标注')
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--out-dir', default='gathered_v2',
                    help='输出子目录（相对 data-root）')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0,
                    help='每个 split 最多处理帧数(0=全量)')
    args = ap.parse_args()

    out_dir = os.path.join(args.data_root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for split in ('train', 'val'):
        sub = os.path.join(args.data_root, f'{split}_subscenes.txt')
        with open(sub) as f:
            lines = [l.strip() for l in f if l.strip()]
        if args.limit and args.limit > 0:
            lines = lines[:args.limit]
        for rel in lines:
            # rel 形如 gathered_data/scene/frame.pkl
            tasks.append((os.path.join(args.data_root, rel), out_dir, split))
        print(f'[{split}] 待处理 {len(lines)} 帧')

    entries = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        for e in ex.map(process_one, tasks, chunksize=64):
            entries.append(e)
            done += 1
            if done % 2000 == 0:
                print(f'  已生成 {done}/{len(tasks)}')

    # 类别统计（抽样）
    from collections import Counter
    cnt = Counter()
    for e in entries[:: max(1, len(entries) // 500)]:
        with open(os.path.join(args.data_root, e['pkl_path']), 'rb') as f:
            t = pickle.load(f)['target_1_4']
        for lb in np.unique(t).tolist():
            cnt[lb] += 1
    print(f'\n总计 {len(entries)} 帧')
    print('抽样类别出现频次:', dict(sorted(cnt.items())))

    out_json = os.path.join(args.data_root, 'regen_v2_infos.json')
    meta = {
        'description': 'OccScanNet 重生成 3D voxel [64,64,32]（0.075m, '
                       '4.8x4.8x2.4m）',
        'grid': [NY, NX, NZ], 'voxel_size': VX,
        'scene_size': list(SCENE_SIZE), 'z_origin': Z0,
        'label_rule': '视锥外->255(unknown); 视锥内保留作者标注(0/1~11/255)',
        'cam2ego': 'ego=voxel box 系(原点voxel_origin, 轴对齐世界); '
                   'cam2ego=[[R_cw, t_cw-voxel_origin]]',
    }
    with open(out_json, 'w') as f:
        json.dump({'meta': meta, 'data_list': entries}, f, indent=1)
    print(f'输出目录: {os.path.abspath(out_dir)}')
    print(f'索引:    {os.path.abspath(out_json)}')


if __name__ == '__main__':
    main()
