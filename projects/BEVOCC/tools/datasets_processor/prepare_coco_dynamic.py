# ------------------------------------------------------------------------
# 从 COCO2017 提取 person / dog / cat 的实例分割掩码 -> 语义分割图
#
# 输出：
#   1. seg_label_pcd/ 目录下每张图一个 8-bit PNG（值 = COCO 官方 category_id，
#      person=1 / dog=18 / cat=17，0 = 未标注背景）。
#   2. coco_dynamic_infos.json —— 关联信息（RGB 图像路径 <-> seg 路径 +
#      每张图的实例明细），供 COCODynamicDataset 读取。
#
# 过滤规则（避免"稠密/小人"难点，贴合相机前 5m 大目标场景）：
#   - person：bbox 面积占图比例 >= min_person_ratio 才保留（小/远的人剔除）；
#     且每图最多保留 max_person 个（按掩码面积降序，超过的剔除）。
#   - dog/cat：bbox 比例 >= min_catdog_ratio，每图最多 max_catdog 个。
#   - 被剔除实例的像素 -> 0（未标注），dataset 里映射为 ignore(255)。
#
# 使用 COCO 原始 80 类标注（instances_*.json 里的 category_id，非 0-based
# 索引），后续由 COCODynamicDataset 在线映射到 SUNRGBDSegDataset 14 类。
#
# 用法::
#     python projects/BEVOCC/tools/prepare_coco_dynamic.py \
#         --coco-root data/coco \
#         --max-images 30000   # 0 表示不限制
# ------------------------------------------------------------------------
import argparse
import gc
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from pycocotools import mask as mask_util

TARGET_NAMES = ('person', 'dog', 'cat')
_IMG_FMT = '{:012d}.jpg'
_SEG_FMT = '{:012d}.png'


def parse_args():
    ap = argparse.ArgumentParser(
        description='从 COCO2017 提取 person/dog/cat 语义分割图')
    ap.add_argument('--coco-root', default='data/coco',
                    help='COCO 根目录（含 train2017/ val2017/ annotations/）')
    ap.add_argument('--ann-train',
                    default='data/coco/annotations/instances_train2017.json')
    ap.add_argument('--ann-val',
                    default='data/coco/annotations/instances_val2017.json')
    ap.add_argument('--seg-dir', default='seg_label_pcd',
                    help='分割图输出目录（相对 coco-root）')
    ap.add_argument('--out-json', default='coco_dynamic_infos.json',
                    help='关联信息 json（相对 coco-root）')
    # 过滤参数
    ap.add_argument('--min-person-ratio', type=float, default=0.01,
                    help='person bbox 面积占比下限（< 1% 视为小/远，剔除）')
    ap.add_argument('--min-catdog-ratio', type=float, default=0.005,
                    help='dog/cat bbox 面积占比下限')
    ap.add_argument('--max-person', type=int, default=6,
                    help='每图最多保留 person 数（稠密人群剔除，0=不限）')
    ap.add_argument('--max-catdog', type=int, default=4,
                    help='每图最多保留 dog/cat 数')
    ap.add_argument('--max-images', type=int, default=0,
                    help='每个划分最多处理图像数（0=不限制），超出随机抽样')
    ap.add_argument('--num-workers', type=int, default=4,
                    help='掩码渲染并行进程数')
    ap.add_argument('--seed', type=int, default=2026)
    return ap.parse_args()


def load_coco(ann_path):
    """加载 json，只保留 person/dog/cat 的 ann，尽早释放大 dict。"""
    with open(ann_path) as f:
        data = json.load(f)
    cat_name = {c['id']: c['name'] for c in data['categories']}
    target_ids = {
        name: cid for cid, name in cat_name.items() if name in TARGET_NAMES
    }
    images = {im['id']: im for im in data['images']}
    anns = [
        a for a in data['annotations']
        if a['category_id'] in target_ids.values() and not a['iscrowd']
    ]
    del data
    gc.collect()
    return cat_name, images, anns, target_ids


def _bbox_area_ratio(a, image_area):
    _, _, w, h = a['bbox']
    return (w * h) / image_area


def filter_and_rank(anns, image_area, ratio_thr, max_count):
    """按 bbox 面积占比过滤，再按掩码面积降序，最后截断到 max_count。"""
    kept = [a for a in anns if _bbox_area_ratio(a, image_area) >= ratio_thr]
    kept.sort(key=lambda a: a['area'], reverse=True)
    if max_count and max_count > 0 and len(kept) > max_count:
        kept = kept[:max_count]
    return kept


def _decode_mask(segmentation, H, W):
    """COCO segmentation（多边形 list 或 RLE dict）-> bool 掩码。"""
    if isinstance(segmentation, dict):
        return mask_util.decode(segmentation) > 0
    rles = mask_util.frPyObjects(segmentation, H, W)
    m = mask_util.decode(rles)
    if m.ndim == 3:
        m = m.sum(axis=2)
    return m > 0


def render_one(task):
    """进程池 worker：渲染一张图的语义分割图并写 PNG。"""
    out_path, H, W, instances = task
    sem = np.zeros((H, W), dtype=np.uint8)
    for inst in instances:  # 已按面积降序，重叠时大实例覆盖小实例
        m = _decode_mask(inst['segmentation'], H, W)
        sem[m] = inst['category_id']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, sem)
    return out_path


def build_entries(ann_path, split, args):
    """加载一个 split，过滤，返回候选条目 + 渲染任务 + 类别元信息。"""
    cat_name, images, anns, target_ids = load_coco(ann_path)
    print(f'[{split}] 原始 ann 数量(仅 person/dog/cat, iscrowd=0): '
          f'{len(anns)}')
    img_anns = defaultdict(list)
    for a in anns:
        img_anns[a['image_id']].append(a)

    pid = target_ids['person']
    entries, stats = [], defaultdict(int)
    for img_id, anns_i in img_anns.items():
        im = images.get(img_id)
        if im is None:
            continue
        W, H = im['width'], im['height']
        image_area = W * H
        person_anns = [a for a in anns_i if a['category_id'] == pid]
        other_anns = [a for a in anns_i if a['category_id'] != pid]
        person_kept = filter_and_rank(person_anns, image_area,
                                      args.min_person_ratio, args.max_person)
        other_kept = filter_and_rank(other_anns, image_area,
                                     args.min_catdog_ratio, args.max_catdog)
        kept = person_kept + other_kept
        if not kept:
            continue
        kept.sort(key=lambda a: a['area'], reverse=True)
        for a in kept:
            stats[cat_name[a['category_id']]] += 1
        entries.append({
            'img_path': f'{split}2017/{_IMG_FMT.format(img_id)}',
            'seg_path': f"{args.seg_dir}/{_SEG_FMT.format(img_id)}",
            'split': split,
            'sample_idx': img_id,
            'height': H,
            'width': W,
            # 渲染用完整实例（含 segmentation），完成后弹出，不进 json
            '_render_instances': kept,
            'instances': [{
                'category_id': a['category_id'],
                'category_name': cat_name[a['category_id']],
                'bbox': [round(x, 2) for x in a['bbox']],
                'area': round(a['area'], 2),
            } for a in kept],
        })
    print(f'[{split}] 过滤后图像数: {len(entries)}, 各实例数: '
          f'{dict(stats)}')
    return entries, stats, cat_name, target_ids


def main():
    args = parse_args()
    random.seed(args.seed)
    seg_out_dir = os.path.join(args.coco_root, args.seg_dir)
    os.makedirs(seg_out_dir, exist_ok=True)

    all_entries = []
    cat_name = target_ids = None
    for ann_path, split in ((args.ann_train, 'train'), (args.ann_val, 'val')):
        entries, stats, cat_name, target_ids = build_entries(
            ann_path, split, args)
        # 超过 max-images 时按种子随机抽样
        if args.max_images and args.max_images > 0 \
                and len(entries) > args.max_images:
            entries = random.sample(entries, args.max_images)
            print(f'[{split}] 抽样至 {len(entries)} 张 (seed={args.seed})')
        all_entries += entries

    # 实例统计基于最终（抽样后）条目
    all_stats = defaultdict(int)
    for e in all_entries:
        for inst in e['instances']:
            all_stats[inst['category_name']] += 1

    # 并行渲染分割图
    tasks = []
    for e in all_entries:
        img_id = e['sample_idx']
        tasks.append((os.path.join(seg_out_dir, _SEG_FMT.format(img_id)),
                      e['height'], e['width'], e['_render_instances']))
        e.pop('_render_instances', None)
    print(f'开始渲染 {len(tasks)} 张分割图 (workers={args.num_workers})...')
    done = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        for _ in ex.map(render_one, tasks):
            done += 1
            if done % 500 == 0:
                print(f'  已渲染 {done}/{len(tasks)}')

    out_json = os.path.join(args.coco_root, args.out_json)
    meta = {
        'description':
            'COCO2017 person/dog/cat 语义分割（值=COCO官方category_id）',
        'classes': {name: cid for name, cid in target_ids.items()},
        'seg_values': {
            'person': target_ids['person'],
            'dog': target_ids['dog'],
            'cat': target_ids['cat'],
        },
        'unannotated': 0,
        'filter': {
            'min_person_ratio': args.min_person_ratio,
            'min_catdog_ratio': args.min_catdog_ratio,
            'max_person': args.max_person,
            'max_catdog': args.max_catdog,
            'seed': args.seed,
        },
    }
    with open(out_json, 'w') as f:
        json.dump({'meta': meta, 'data_list': all_entries}, f, indent=1)
    print(f'\n总计: 图像 {len(all_entries)} 张, 实例 {dict(all_stats)}')
    print(f'分割图目录: {os.path.abspath(seg_out_dir)}')
    print(f'关联信息:   {os.path.abspath(out_json)}')


if __name__ == '__main__':
    main()
