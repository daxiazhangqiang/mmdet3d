# ------------------------------------------------------------------------
# 验证 BEV 可视化里"大片白色 empty"与"外圈灰色 unknown"到底由哪条规则产生
#
# generate_gt.py 的三条规则（在 3D 体素上）：
#   R3 房间外:  非 0 体素(XY 世界)包围盒之外 -> 强制 255 (unknown)
#   R4 房间内:  投影不进图像(视锥外)         -> 强制 0   (empty)
#   R2 视锥内:  继承 CompleteScanNet: 0=自由空间 / 1~11 语义 / 255=重建缺口
#
# 本脚本对随机帧：
#   1. 复算房间 XY 包围盒 in_bbox、视锥可投影 proj
#   2. 逐体素把 label 归因到规则，按列聚合
#   3. 与 prepare 的 BEV 塌缩结果对照：
#      白(empty) 是否 = 包围盒内 & 视锥投影不到（R4 主导）?
#      灰(255)   是否 = 包围盒外（R3 主导）?
# 用法::
#     python projects/BEVOCC/tools/analyze_bev_rules.py --num 6 --seed 1
# ------------------------------------------------------------------------
import argparse
import os
import pickle
import random
import glob

import numpy as np

VX = 0.08
Z0 = -0.05
NY = NX = 60
NZ = 36
HEIGHT = 1.5


def projectable(world, voxel_origin, cam_pose, intrinsic, W=1296, H=968):
    """体素中心投影是否落在图像内且位于相机前方。"""
    w = world + voxel_origin.reshape(1, 3)
    inv = np.linalg.inv(cam_pose)
    cam = (inv[:3, :3] @ w.T + inv[:3, 3:]).T
    K = intrinsic[:3, :3]
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u, v = pix[:, 0], pix[:, 1]
    return (u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam[:, 2] > 0)


def analyze(pkl_path):
    d = pickle.load(open(pkl_path, 'rb'))
    t = np.asarray(d['target_1_4']).reshape(NY, NX, NZ).astype(np.int64)
    voxel_origin = np.asarray(d['voxel_origin'], np.float64)
    cam_pose = np.asarray(d['cam_pose'], np.float64)
    intrinsic = np.asarray(d['intrinsic'], np.float64)

    # --- 房间 XY 包围盒（generate_gt 第3步: 所有 label>0 体素）---
    nz = np.where(t != 0)
    x0, x1 = nz[1].min(), nz[1].max()
    y0, y1 = nz[0].min(), nz[0].max()
    in_bbox = np.zeros((NY, NX), bool)
    in_bbox[y0:y1 + 1, x0:x1 + 1] = True

    # --- 逐体素: 世界坐标 + 是否可投影 ---
    iy, ix, iz = np.indices((NY, NX, NZ))
    world = np.stack([ix * VX, iy * VX, iz * VX], -1) + VX / 2.0
    proj = projectable(world.reshape(-1, 3), voxel_origin, cam_pose,
                       intrinsic).reshape(NY, NX, NZ)

    # --- 只保留底表面 z<1.5 的层（与 prepare 一致）---
    zok = (Z0 + np.arange(NZ) * VX) < HEIGHT
    tz, prz = t[:, :, zok], proj[:, :, zok]
    inb = in_bbox[:, :, None]

    sem = (tz >= 1) & (tz <= 11)
    emp = tz == 0
    unk = tz == 255
    outside = ~in_bbox[:, :, None]

    # 规则归因（逐体素）-> 每列出现次数
    n_sem = (sem & inb).sum(2)                    # 视锥内语义
    n_frust_emp = (emp & prz).sum(2)              # R2: 视锥内自由空间 -> 0
    n_forced_emp = (emp & inb & ~prz).sum(2)      # R4: 房间内视锥外 -> 强制0
    n_bbox_unk = (unk & outside).sum(2)           # R3: 包围盒外 -> 255
    n_recon_unk = (unk & inb).sum(2)              # 重建缺口255(房间内)

    # --- 与 prepare 相同的 BEV 塌缩 ---
    counts = np.stack([(tz == c).sum(2) for c in range(1, 12)], 0)
    has_sem = counts.max(0) > 0
    dom = counts.argmax(0) + 1
    has_empty = (~has_sem) & (tz == 0).any(2)
    bev = np.full((NY, NX), 255, np.uint8)
    bev[has_sem] = dom[has_sem]
    bev[has_empty] = 0

    # 视锥足迹（该列下方 1.5m 内至少有一个可投影体素）
    frustum_foot = prz.any(2)

    # --- 对照统计 ---
    res = {}
    res['bbox'] = (int(x0), int(y0), int(x1), int(y1))  # grid 索引 [x0,y0,x1,y1]

    # 白色 empty 格：R4(强制0) 与 R2(视锥内自由空间) 各自贡献多少列
    wh = bev == 0
    wh_r4 = wh & (n_forced_emp > 0)         # 该列存在"房间内视锥外"强制0
    wh_r2 = wh & (n_forced_emp == 0) & (n_frust_emp > 0)
    # 白色格与"包围盒内&无视锥投影"（R4 完整预测）重合度
    r4_pred = in_bbox & ~frustum_foot
    res['white_total'] = int(wh.sum())
    res['white_R4_has_forced_empty'] = int(wh_r4.sum())
    res['white_only_R2_free'] = int(wh_r2.sum())
    res['white_eq_R4_pred(bbox&~frustum)'] = int((wh & r4_pred).sum())
    res['R4_pred_total'] = int(r4_pred.sum())

    # 灰色 unknown 格：R3(包围盒外) 与 重建缺口
    gr = bev == 255
    gr_r3 = gr & (n_bbox_unk > 0)
    gr_only_recon = gr & (n_bbox_unk == 0) & (n_recon_unk > 0)
    res['gray_total'] = int(gr.sum())
    res['gray_R3_outside_bbox'] = int(gr_r3.sum())
    res['gray_only_recon_gap'] = int(gr_only_recon.sum())
    # 灰色格与 R3 预测(包围盒外)重合度
    res['gray_eq_R3_pred(~bbox)'] = int((gr & ~in_bbox).sum())
    res['R3_pred_total'] = int((~in_bbox).sum())

    # 视锥足迹内的格类型分布（看"视锥内到底是否该有灰/白"）
    ft = frustum_foot
    res['frustum_footprint_cells'] = int(ft.sum())
    res['  ...其中 white'] = int((ft & wh).sum())
    res['  ...其中 gray'] = int((ft & gr).sum())
    res['  ...其中 sem'] = int((ft & (bev != 0) & (bev != 255)).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--num', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    pkls = sorted(glob.glob(os.path.join(args.data_root,
                                         'gathered_data', '*', '*.pkl')))
    rng = random.Random(args.seed)
    chosen = rng.sample(pkls, min(args.num, len(pkls)))

    keys = ['bbox', 'white_total', 'white_R4_has_forced_empty',
            'white_only_R2_free', 'white_eq_R4_pred(bbox&~frustum)',
            'R4_pred_total', 'gray_total', 'gray_R3_outside_bbox',
            'gray_only_recon_gap', 'gray_eq_R3_pred(~bbox)', 'R3_pred_total',
            'frustum_footprint_cells', '  ...其中 white',
            '  ...其中 gray', '  ...其中 sem']
    print(f"{'frame':<36}" + ''.join(f'{k:>22}' for k in keys))
    tot = {k: 0 for k in keys if k != 'bbox'}
    for p in chosen:
        tag = os.path.relpath(p, args.data_root)
        r = analyze(p)
        print(f"{tag:<36}" + ''.join(f'{str(r[k]):>22}' for k in keys))
        for k in tot:
            tot[k] += r[k]
    print()
    print('===== 合计 / 平均 =====')
    for k, v in tot.items():
        if 'total' in k or k.startswith('  '):
            print(f'  {k:<34} {v}')
    # 汇总比例
    W = tot['white_total'] or 1
    G = tot['gray_total'] or 1
    print(f'\n白色格占比: R4(房间内视锥外强制0)列 {tot["white_R4_has_forced_empty"]/W*100:.1f}%  '
          f'| 仅R2(视锥内自由空间)列 {tot["white_only_R2_free"]/W*100:.1f}%')
    print(f'灰色格占比: R3(包围盒外)列 {tot["gray_R3_outside_bbox"]/G*100:.1f}%  '
          f'| 仅重建缺口列 {tot["gray_only_recon_gap"]/G*100:.1f}%')
    print(f'白色格 ≈ R4预测(包围盒内&无视锥投影): '
          f'{tot["white_eq_R4_pred(bbox&~frustum)"]/W*100:.1f}%')
    print(f'灰色格 ≈ R3预测(包围盒外): '
          f'{tot["gray_eq_R3_pred(~bbox)"]/G*100:.1f}%')


if __name__ == '__main__':
    main()
