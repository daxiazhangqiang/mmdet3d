# ------------------------------------------------------------------------
# 统计最终 BEV OCC 训练标注：样本数 + 各类别语义像素分布（全量 65,519 帧）
#
# 用法::
#     python projects/BEVOCC/tools/stats_bev_v2.py \
#         --data-root /home/zhangqiang/datasets/OccScanNet
# ------------------------------------------------------------------------
import argparse
import json
import os

import cv2
import numpy as np

CLASS_NAMES = {
    0: 'empty(可通行)', 1: 'ceiling', 2: 'floor(可通行)',
    3: 'wall', 4: 'window', 5: 'chair', 6: 'bed', 7: 'sofa', 8: 'table',
    9: 'tvs', 10: 'furn', 11: 'objs', 255: 'unknown(训练ignore)',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--infos', default='bevocc_v2_infos.json')
    args = ap.parse_args()

    infos = json.load(open(os.path.join(args.data_root, args.infos)))
    dl = infos['data_list']
    print(f'索引元信息: {infos.get("meta", {}).get("collapse", "")}')

    # 样本数
    n_train = sum(1 for e in dl if e['split'] == 'train')
    n_val = sum(1 for e in dl if e['split'] == 'val')
    print(f'\n===== 样本数 =====')
    print(f'  train: {n_train}')
    print(f'  val  : {n_val}')
    print(f'  总计 : {len(dl)}  (每帧一张 64x64 BEV 语义分割图)')

    # 像素统计（全量扫描）
    from collections import Counter
    px = Counter()      # 各类像素总数
    frame_presence = Counter()   # 各类出现的帧数
    N = len(dl)
    per = [0, 0, 0]     # [可通行, 障碍, unknown] 每帧平均比例
    for i, e in enumerate(dl):
        p = os.path.join(args.data_root, e['bev_path'])
        b = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if b is None:
            continue
        u, c = np.unique(b, return_counts=True)
        for lb, cnt in zip(u.tolist(), c.tolist()):
            px[lb] += cnt
        for lb in u.tolist():
            frame_presence[lb] += 1
        total = b.size
        trav = ((b == 0) | (b == 2)).sum()
        obs = ((b >= 1) & (b <= 11) & (b != 2)).sum()
        unk = (b == 255).sum()
        per[0] += trav / total
        per[1] += obs / total
        per[2] += unk / total
        if (i + 1) % 10000 == 0:
            print(f'  已统计 {i + 1}/{N}')

    tot_px = sum(px.values())
    print(f'\n===== 各类别像素分布（全量 {N} 帧 × 64x64 = {tot_px:,} 像素）=====')
    print(f'{"类别":<22}{"像素数":>12}{"占比":>9}{"出现帧数":>10}{"帧覆盖":>8}')
    for lb in sorted(px):
        name = CLASS_NAMES.get(lb, str(lb))
        print(f'{name:<22}{px[lb]:>12,}{px[lb]/tot_px*100:>8.2f}%'
              f'{frame_presence[lb]:>10,}{frame_presence[lb]/N*100:>7.1f}%')

    print(f'\n===== 每帧平均像素占比 =====')
    print(f'  可通行(0+2): {per[0]/N*100:.1f}%  障碍(1,3~11): {per[1]/N*100:.1f}%  '
          f'unknown(255): {per[2]/N*100:.1f}%')


if __name__ == '__main__':
    main()
