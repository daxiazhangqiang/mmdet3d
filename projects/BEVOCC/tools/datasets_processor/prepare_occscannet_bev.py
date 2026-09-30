# ------------------------------------------------------------------------
# 从 OccScanNet 3D OCC 离线生成 2D BEV OCC 真值（单目图像训练用）
#
# 设计：
#   - 高度过滤：只把"底表面 z < height_thr（默认 1.5m，机器人高）"的体素投影到
#     地面 BEV。理由：障碍物只要有一部分低于机器人顶部(1.5m)就会挡路，故用
#     "体素下表面 z < 1.5m" 而非体素中心（更物理正确，只差一层 0.08m）。
#     高于 1.5m 的天花板/悬空物不投影；落地的高大障碍物其近地面部分已包含。
#   - Z 向塌缩（每柱 Y,X）：在参与投影的体素里，对语义类(1~11)做多数投票；
#     empty(0) 优先级最低且不参与投票——只有该列完全没有语义体素时才判 empty，
#     避免"高空 empty 体素多"把地面障碍物误滤成 empty。
#     优先级：语义多数 > empty > unknown(255)。
#   - 输出：60x60 uint8 PNG（值 0=empty, 1~11=语义, 255=unknown），
#     存 data/OccScanNet/bev_label/{scene}/{frame}.png + 索引 json。
#
# 用法::
#     python projects/BEVOCC/tools/prepare_occscannet_bev.py \
#         --data-root data/OccScanNet --height 1.5
#     # 小样本验证: --limit 50 --num-workers 4
# ------------------------------------------------------------------------
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

VX = 0.08          # voxel size (m)
Z0 = -0.05         # 网格 Z 原点（地板下余量，来自 generate_gt.py）
NY = NX = 60       # 水平网格
NZ = 36            # Z 层数


def bev_from_target(target, height=1.5):
    """3D OCC (60,60,36)=[Y,X,Z] -> BEV (60,60) 标签 + 获胜体素世界高度 Z。

    返回:
        bev       : (60,60) uint8，0/1~11/255
        win_z     : (60,60) float，语义格=获胜类体素的平均世界高度(m)；
                    empty 格=0.0；unknown 格=nan
    """
    t = np.asarray(target).reshape(NY, NX, NZ).astype(np.int64)  # [Y,X,Z]
    z_bottom = Z0 + np.arange(NZ) * VX          # 每层体素下表面高度
    zok = z_bottom < height                     # 只保留低于机器人顶部的层
    t = t[:, :, zok]                            # (Y, X, Z')
    z_center_world = z_bottom[zok] + VX / 2.0   # 保留层的世界高度中心 (m)
    zidx = z_center_world[None, None, :]

    counts = np.stack([(t == c).sum(axis=2) for c in range(1, 12)],
                      axis=0)                   # (11, Y, X)
    has_sem = counts.max(axis=0) > 0
    dom_c = counts.argmax(axis=0) + 1           # 获胜语义类(1..11)
    win_z = np.full((NY, NX), np.nan, dtype=np.float64)
    for c in range(1, 12):
        m = (t == c)
        cnt = m.sum(axis=2)
        mask = (dom_c == c) & (cnt > 0)
        win_z[mask] = (zidx * m).sum(axis=2)[mask] / cnt[mask]
    has_empty = (~has_sem) & ((t == 0).any(axis=2))

    bev = np.full((NY, NX), 255, dtype=np.uint8)
    bev[has_sem] = dom_c[has_sem]
    bev[has_empty] = 0
    win_z[has_empty] = 0.0
    return bev, win_z


def process_one(task):
    """进程池 worker：读 pkl -> 塌缩 -> 存 BEV PNG，返回索引条目。"""
    pkl_path, out_rel_dir, height, split = task
    import pickle
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    bev, _ = bev_from_target(d['target_1_4'], height)
    scene = os.path.basename(os.path.dirname(pkl_path))
    frame = os.path.basename(pkl_path)[:-4]
    out_abs = os.path.join(out_rel_dir, scene, frame + '.png')
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    cv2.imwrite(out_abs, bev)  # 2D uint8 -> 灰度 PNG，值保留

    entry = {
        'img_path': f'posed_images/{scene}/{frame}.jpg',
        'depth_path': f'posed_images/{scene}/{frame}.png',
        'bev_path': f'bev_label/{scene}/{frame}.png',
        'split': split,
        'scene': scene,
        'frame': frame,
        'sample_idx': int(frame),
        'cam_pose': np.asarray(d['cam_pose'], dtype=np.float64).tolist(),
        'intrinsic': np.asarray(d['intrinsic'], dtype=np.float64).tolist(),
        'voxel_origin': np.asarray(d['voxel_origin'],
                                    dtype=np.float64).tolist(),
        'height_thr': height,
    }
    return entry


def main():
    ap = argparse.ArgumentParser(description='生成 OccScanNet BEV OCC 真值')
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--height', type=float, default=1.5,
                    help='只投影底表面低于该高度(m)的体素，默认 1.5(机器人高)')
    ap.add_argument('--out-json', default='bevocc_infos.json',
                    help='索引 json（相对 data-root）')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0,
                    help='每个划分最多处理帧数(0=全量)，调试用')
    args = ap.parse_args()

    gathered = os.path.join(args.data_root, 'gathered_data')
    bev_dir = os.path.join(args.data_root, 'bev_label')
    os.makedirs(bev_dir, exist_ok=True)

    tasks = []
    for split in ('train', 'val'):
        sub = os.path.join(args.data_root, f'{split}_subscenes.txt')
        with open(sub) as f:
            lines = [l.strip() for l in f if l.strip()]
        if args.limit and args.limit > 0:
            lines = lines[:args.limit]
        for rel in lines:
            tasks.append((os.path.join(args.data_root, rel), bev_dir,
                          args.height, split))
        print(f'[{split}] 待处理 {len(lines)} 帧')

    print(f'开始生成 BEV GT（height_thr={args.height}m, '
          f'workers={args.num_workers}）...')
    entries = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        for e in ex.map(process_one, tasks, chunksize=64):
            entries.append(e)
            done += 1
            if done % 2000 == 0:
                print(f'  已生成 {done}/{len(tasks)}')

    # 统计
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
        print(f'  label {lb:3d}: 出现于 {cls_img[lb]:7d} 帧 ({cls_img[lb]/N*100:5.1f}%)')

    out_json = os.path.join(args.data_root, args.out_json)
    meta = {
        'description': 'OccScanNet 2D BEV OCC GT（单目训练）',
        'grid': [60, 60], 'voxel_size': VX, 'scene_size': [4.8, 4.8],
        'collapse': 'Z向: 语义多数(1~11) > empty(0) > unknown(255); '
                    'empty不参与投票',
        'height_thr_m': args.height,
        'height_rule': '只投影体素下表面 z < height_thr 的层',
    }
    with open(out_json, 'w') as f:
        json.dump({'meta': meta, 'data_list': entries}, f, indent=1)
    print(f'BEV 目录: {os.path.abspath(bev_dir)}')
    print(f'索引:    {os.path.abspath(out_json)}')


if __name__ == '__main__':
    main()
