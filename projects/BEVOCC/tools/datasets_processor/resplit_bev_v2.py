# ------------------------------------------------------------------------
# 重划分 BEV OCC 数据集：验证集只保留 N=5000，其余全部并入训练集
#   - 更新 train_subscenes.txt / val_subscenes.txt（权威划分）
#   - 同步更新 bevocc_v2_infos.json 里每条 data_list 的 split
#   （gathered_v2 pkl 里的 'split' 字段为旧值，未被训练读取，可忽略）
#
# 用法::
#     python projects/BEVOCC/tools/resplit_bev_v2.py \
#         --data-root /home/zhangqiang/datasets/OccScanNet --val-num 5000
# ------------------------------------------------------------------------
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/OccScanNet')
    ap.add_argument('--val-num', type=int, default=5000, help='验证集保留帧数')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    root = args.data_root
    tr = [l.strip() for l in open(os.path.join(root, 'train_subscenes.txt'))
          if l.strip()]
    va = [l.strip() for l in open(os.path.join(root, 'val_subscenes.txt'))
          if l.strip()]
    print(f'原划分: train={len(tr)}, val={len(va)}')

    rng = random.Random(args.seed)
    new_val = rng.sample(va, min(args.val_num, len(va)))
    moved = [v for v in va if v not in set(new_val)]
    new_train = tr + moved
    print(f'新划分: train={len(new_train)}, val={len(new_val)} '
          f'(从旧val移入train {len(moved)})')

    with open(os.path.join(root, 'train_subscenes.txt'), 'w') as f:
        f.write('\n'.join(sorted(new_train)))
    with open(os.path.join(root, 'val_subscenes.txt'), 'w') as f:
        f.write('\n'.join(sorted(new_val)))

    # 同步更新 bevocc_v2_infos.json
    val_pairs = set()
    for rel in new_val:
        # rel 形如 gathered_data/scene/frame.pkl
        parts = rel.split('/')
        if len(parts) == 3:
            val_pairs.add((parts[1], parts[2][:-4]))
    infos_path = os.path.join(root, 'bevocc_v2_infos.json')
    infos = json.load(open(infos_path))
    nt = nv = 0
    for e in infos['data_list']:
        e['split'] = ('val' if (e['scene'], e['frame']) in val_pairs
                      else 'train')
        nt += e['split'] == 'train'
        nv += e['split'] == 'val'
    with open(infos_path, 'w') as f:
        json.dump(infos, f, indent=1)
    print(f'infos json 更新: train={nt}, val={nv}')


if __name__ == '__main__':
    main()
