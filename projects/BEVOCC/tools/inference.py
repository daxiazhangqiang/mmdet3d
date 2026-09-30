# ------------------------------------------------------------------------
# BEVOCC/seg 多任务模型单图推理可视化脚本
#
# 用法::
#     python projects/BEVOCC/tools/inference.py \
#         --config projects/BEVOCC/configs/bevocc_seg_overfit.py \
#         --checkpoint work_dirs/bevocc_seg_overfit_1000ep/best_SUNRGBD_sunrgbd_seg_mIoU_epoch_300.pth \
#         --input-dir zhangqiang/bevocc_test \
#         --output-dir work_dirs/bevocc_infer
#
# 对输入文件夹里每张图片，模型同时输出两个任务的可视化：
#   - {原图名}_seg.png     : 原图 + 图像语义分割预测叠加（数据集类 palette）
#   - {原图名}_bevocc.png  : 原图(左) + BEV 2D OCC 预测(右, 64x64 上采样)
# 图例单独保存（固定信息，不重复叠加到每张图）：legend_seg.png / legend_bevocc.png
# 加 --compare-gt 时额外输出 GT 对比：{原图名}_seg_gt.png / {原图名}_bevocc_gt.png
#
# 配色：直接用数据集类 METAINFO 定义（SUNRGBDSegDataset 14 类；
#   BEVOCCScanNetDataset 12 类 ISO12_RGB），与训练/GT 保持一套颜色。
#
# 相机参数：BEVOCC 头需要 cam2img/lidar2cam 做 3D 位置编码。若输入目录下存在
#   cams.json（或 scannet_cams.json），且文件名在其中，则用其真实相机参数；
#   否则（SUNRGBD/COCO 图像）用单位矩阵（bevocc 输出无意义，仅保证出图）。
#
# 数据变换：与训练管线保持一致——非 ScanNet 图像用保比+pad(letterbox)，
#   ScanNet 图像用固定拉伸(ResizeBEVOCC keep_ratio=False)。
# ------------------------------------------------------------------------
import argparse
import glob
import json
import os
import os.path as osp
from collections import defaultdict

import cv2
import numpy as np
import torch

import mmcv
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.utils import mkdir_or_exist
from mmengine.utils.dl_utils import set_multi_processing

from mmdet3d.structures import Det3DDataSample

from projects.BEVOCC.seg.dataset import SUNRGBDSegDataset
from projects.BEVOCC.bevocc.dataset import BEVOCCScanNetDataset
from projects.BEVOCC.bevocc.bev_classes import BEVOCC_NUM_CLASSES, map_bev_labels
from projects.BEVOCC.seg.metrics import RGBSegMetric
from projects.BEVOCC.bevocc.metrics import BEVOCCMetric

# ---- 逐类 IoU 统计参数（与评测 metric 同一口径） ----
SEG_NUM_CLASSES = 14
BEV_NUM_CLASSES = BEVOCC_NUM_CLASSES  # 10（缩减后）
IGNORE_INDEX = 255

# ---- 配色：直接取自数据集类 METAINFO（训练/预测/GT 统一一套颜色） ----
SEG_PALETTE = list(SUNRGBDSegDataset.METAINFO['palette'])
SEG_NAMES = list(SUNRGBDSegDataset.METAINFO['classes'])
SEG_IGNORE_COLOR = (40, 40, 40)  # 255 ignore 叠加显示色

BEV_PALETTE = list(BEVOCCScanNetDataset.METAINFO['palette'])
BEV_NAMES = list(BEVOCCScanNetDataset.METAINFO['classes'])
BEV_IGNORE_COLOR = tuple(BEVOCCScanNetDataset.METAINFO['ignore_color'])

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    parser = argparse.ArgumentParser(description='BEVOCC/seg 单图推理可视化')
    parser.add_argument('--config', required=True, help='训练/推理 config')
    parser.add_argument('--checkpoint', required=True, help='权重 pth')
    parser.add_argument('--input-dir', required=True, help='输入图片文件夹')
    parser.add_argument('--output-dir', required=True, help='输出文件夹')
    parser.add_argument('--img-size', nargs=2, type=int, default=[640, 384],
                        help='模型输入 (W, H)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--compare-gt', action='store_true',
                        help='额外输出 GT 可视化（_seg_gt / _bevocc_gt）')
    return parser.parse_args()


def colorize(labels, palette, ignore=255, ignore_color=(80, 80, 80)):
    """把标签图 (H,W) 上色为 (H,W,3) uint8（BGR，供 OpenCV 显示）。

    palette 按 RGB 定义（与各数据集 METAINFO 一致），输出时反转通道为 BGR。
    """
    H, W = labels.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    mask_ign = labels == ignore
    for c, color in enumerate(palette):
        mask = (labels == c) & (~mask_ign)
        if mask.any():
            out[mask] = color[::-1]  # RGB -> BGR
    out[mask_ign] = ignore_color[::-1]
    return out


def overlay_seg(img, seg_map, alpha=0.6):
    """把分割图(与 img 同尺寸)半透明叠加到原图。"""
    color = colorize(seg_map, SEG_PALETTE, ignore=255, ignore_color=(40, 40, 40))
    return cv2.addWeighted(img, 1 - alpha, color, alpha, 0)


def letterbox_resize(img, size=(640, 384)):
    """保比缩放 + pad 到 (W,H)。返回 (resized_img, scale, new_size, pad)。"""
    W, H = size
    h0, w0 = img.shape[:2]
    scale = min(W / w0, H / h0)
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    resized = mmcv.imresize(img, (nw, nh))
    padded = mmcv.impad(resized, shape=(H, W), pad_val=0)
    return padded, scale, (nw, nh), (H - nh, W - nw)


def load_cams(input_dir):
    """从输入目录读取 cams.json / scannet_cams.json，返回 {name: {cam2img, lidar2cam}}。
    key 统一为不带扩展名的图片名（如 '00000'），兼容 json 里带/不带后缀的写法。"""
    cams = {}
    for fn in ('cams.json', 'scannet_cams.json'):
        p = osp.join(input_dir, fn)
        if osp.exists(p):
            with open(p) as f:
                for k, v in json.load(f).items():
                    cams[osp.splitext(osp.basename(k))[0]] = v
    return cams


def build_model(cfg, checkpoint, device):
    from mmengine.utils import import_modules_from_strings
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet3d')
    from mmdet3d.registry import MODELS
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location=device, strict=True)
    model.eval()
    model.to(device)
    return model


_DS_SHORT = {
    'SUNRGBDSegDataset': 'SUNRGBD',
    'COCODynamicDataset': 'COCO',
    'BEVOCCScanNetDataset': 'BEVOCC',
}


def build_gt_map(cfg):
    """从 config 里的 train 数据集配置构建 {图片名: {seg_path/bev_path/class_mapping}}。
    用于 --compare-gt：GT 与预测同一套数据（即过拟合训练样本）。
    entry['dataset'] 记录来源数据集短名（SUNRGBD/COCO/BEVOCC）。"""
    from mmdet.registry import DATASETS as DET_DATASETS
    gt_map = {}
    sub_cfgs = cfg.train_dataloader.dataset.datasets
    for ds_cfg in sub_cfgs:
        ds = DET_DATASETS.build(ds_cfg)
        ds_name = _DS_SHORT.get(ds_cfg['type'].split('.')[-1], ds_cfg['type'])
        for i in range(len(ds)):
            info = ds.get_data_info(i)
            name = osp.splitext(osp.basename(info['img_path']))[0]
            entry = gt_map.setdefault(name, {})
            entry['dataset'] = ds_name
            if 'seg_path' in info:
                entry['seg_path'] = info['seg_path']
                entry['class_mapping'] = getattr(ds, '_class_mapping', None)
            if 'bev_occ_path' in info:
                entry['bev_path'] = info['bev_occ_path']
    print(f'[inference] GT 映射条目: {len(gt_map)}')
    return gt_map


def make_legend(palette, names, ignore_color=None, ignore_name=None,
                title=''):
    """生成图例图（固定信息，单独存放）。返回 (H,W,3) BGR。

    布局按文本实际宽度动态计算：
      - 每列宽度 = 色块宽 + 文字间距 + 该列最长文本宽（避免文字伸到下一列
        色块上造成重叠）；
      - 画布宽 ≥ 标题文本宽 + 边距（避免标题/文字被右侧裁切）。
    """
    items = list(zip(names, palette))
    if ignore_color is not None and ignore_name is not None:
        items.append((ignore_name, ignore_color))
    n_cols = 2
    n = len(items)
    n_rows = (n + n_cols - 1) // n_cols
    sw, sh, pad, text_gap, col_gap = 76, 30, 20, 12, 40
    title_h = 46 if title else 0
    font_scale, thickness = 0.55, 1
    title_scale, title_thick = 0.9, 2

    # 逐项量文本宽，得到每列最大文本宽 + 行高
    col_text_w = [0, 0]
    row_h = 0
    for idx, (nm, _c) in enumerate(items):
        (tw, th), _ = cv2.getTextSize(f'{idx:02d} {nm}', _FONT, font_scale,
                                      thickness)
        col_text_w[idx % n_cols] = max(col_text_w[idx % n_cols], tw)
        row_h = max(row_h, sh + 16)  # 保证色块与文字竖向有间隔

    col_w = [sw + text_gap + col_text_w[c] for c in range(n_cols)]
    W = pad * 2 + sum(col_w) + col_gap * (n_cols - 1)
    if title:
        (ttw, _), _ = cv2.getTextSize(title, _FONT, title_scale, title_thick)
        W = max(W, ttw + pad * 2)
    H = pad * 2 + n_rows * row_h + title_h
    legend = np.full((H, W, 3), 255, dtype=np.uint8)

    if title:
        cv2.putText(legend, title, (pad, pad + 26), _FONT, title_scale,
                    (0, 0, 0), title_thick, cv2.LINE_AA)
    for idx, (nm, color) in enumerate(items):
        r, c = divmod(idx, n_cols)
        x = pad + sum(col_w[:c]) + c * col_gap
        y = pad + title_h + r * row_h
        cv2.rectangle(legend, (x, y), (x + sw, y + sh),
                      tuple(int(v) for v in color)[::-1], -1)  # RGB->BGR
        cv2.putText(legend, f'{idx:02d} {nm}', (x + sw + text_gap, y + sh - 7),
                    _FONT, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return legend


def _map_seg(seg, mapping):
    """把原始类别 seg（uint8）映射到训练类别（未映射 -> 255）。"""
    lut = np.full(256, 255, dtype=np.int64)
    if mapping:
        for raw_id, new_id in mapping.items():
            if new_id is not None and new_id >= 0:
                lut[int(raw_id) % 256] = int(new_id)
    else:
        lut[0] = 255
        lut[1:256] = np.arange(1, 256)
    return lut[seg]


def load_seg_gt(entry, img_shape):
    """加载并映射 seg GT 到原图尺寸。img_shape=(H0,W0)。"""
    seg = cv2.imread(entry['seg_path'], cv2.IMREAD_UNCHANGED)
    if seg is None:
        return None
    seg = _map_seg(seg, entry.get('class_mapping'))
    H0, W0 = img_shape
    return cv2.resize(seg.astype(np.uint8), (W0, H0),
                      interpolation=cv2.INTER_NEAREST)


def seg_gt_model_res(entry, img_shape):
    """重建与训练管线 ResizeSeg(keep_ratio=True, seg_map_size=(160,96)) 一致的
    模型分辨率 seg GT：(640,384) 右下 pad(255) -> (160,96)。
    用于逐类 IoU —— 与评测 metric 在 96x160 上计算完全同口径。"""
    seg = cv2.imread(entry['seg_path'], cv2.IMREAD_UNCHANGED)
    if seg is None:
        return None
    seg = _map_seg(seg, entry.get('class_mapping')).astype(np.uint8)
    H0, W0 = img_shape
    W, H = 640, 384
    sf = min(W / W0, H / H0)
    nw, nh = int(round(W0 * sf)), int(round(H0 * sf))
    seg = cv2.resize(seg, (nw, nh), interpolation=cv2.INTER_NEAREST)
    seg = cv2.copyMakeBorder(seg, 0, H - nh, 0, W - nw, cv2.BORDER_CONSTANT,
                             value=IGNORE_INDEX)
    seg = cv2.resize(seg, (160, 96), interpolation=cv2.INTER_NEAREST)
    return seg.astype(np.int64)


def infer_one(model, img_path, cams, img_size, device):
    """对单张图片做 seg + bevocc 推理，返回可视化结果与名称。"""
    W, H = img_size
    name = osp.splitext(osp.basename(img_path))[0]
    img = mmcv.imread(img_path)  # BGR (H0,W0,3)
    if img is None:
        return None
    ori_h, ori_w = img.shape[:2]

    # 相机参数：cams 里有则用真实值（ScanNet），否则单位矩阵（出图用）
    cam = cams.get(name)
    if cam is not None:
        cam2img = [np.asarray(cam['cam2img'][0], dtype=np.float64)]
        lidar2cam = [np.asarray(cam['lidar2cam'][0], dtype=np.float64)]
    else:
        cam2img = [np.eye(3, dtype=np.float64)]
        lidar2cam = [np.eye(4, dtype=np.float64)]

    # 数据变换：ScanNet(有 cams) 用 keep_ratio 等比例缩放（与 ResizeBEVOCC
    # keep_ratio=True 一致）+ 内参同步缩放；不足部分由 data_preprocessor 的
    # pad_size_divisor=32 补齐。SUNRGBD/COCO 用 letterbox。
    if cam is not None:
        sf = min(W / ori_w, H / ori_h)
        nw, nh = int(round(ori_w * sf)), int(round(ori_h * sf))
        img_in = mmcv.imresize(img, (nw, nh))
        c2i = np.asarray(cam2img[0], dtype=np.float64).copy()
        c2i[0] *= nw / ori_w
        c2i[1] *= nh / ori_h
        cam2img = [c2i]
        content_shape = (nh, nw)
        box = (W, H, 0, 0)  # (nw, nh, pad_top, pad_left) 占位
    else:
        img_in, _, (nw, nh), (pad_top, pad_left) = letterbox_resize(
            img, (W, H))
        content_shape = (H, W)
        box = (nw, nh, pad_top, pad_left)

    # 组装成模型输入（走 data_preprocessor 归一化/stack/pad；pad_shape 由
    # preprocessor 按 pad_size_divisor=32 设置）
    ds = Det3DDataSample()
    ds.set_metainfo({
        'ori_shape': (ori_h, ori_w),
        'img_shape': content_shape,
        'cam2img': cam2img,
        'lidar2cam': lidar2cam,
        'box_type_3d': 'LiDAR',
    })
    img_tensor = torch.from_numpy(img_in.transpose(2, 0, 1)).float()
    data = {'inputs': {'img': [img_tensor]}, 'data_samples': [ds]}
    data = model.data_preprocessor(data, False)  # -> inputs['imgs'] 4D
    data_samples = data['data_samples']

    with torch.no_grad():
        feats = model.extract_feat(data['inputs'])
        # ---- 语义分割 head：主分割图取第一个 seg 型 head（静态 0~10）；
        #      若还有第二个 seg head（动态 COCO person/cat/dog，编号独立），
        #      这里不强行融合（需部署侧按目标全局标签再映射），只跑静态 ----
        for head in model.bbox_heads:
            if not hasattr(head, 'bev_level'):
                head.predict(feats, data_samples)   # -> pred_seg_map
                break
        # ---- BEVOCC head ----
        for head in model.bbox_heads:
            if hasattr(head, 'bev_level'):
                head.predict(feats, data_samples)   # -> pred_bev_occ

    seg_map = data_samples[0].pred_seg_map.long().cpu().numpy()  # (96, 160)
    bev_map = data_samples[0].pred_bev_occ.long().cpu().numpy()  # (64, 64)

    # ---- seg 可视化：映射回原图 ----
    if cam is not None:
        seg_ori = cv2.resize(seg_map.astype(np.uint8), (ori_w, ori_h),
                             interpolation=cv2.INTER_NEAREST)
    else:
        # letterbox(右下 pad)：图像内容在左上 [0:nh, 0:nw]，pad 区在右下。
        # 回切必须取左上内容区，否则取到 pad 区导致可视化错位。
        nw, nh = box[0], box[1]
        seg640 = cv2.resize(seg_map.astype(np.uint8), (W, H),
                            interpolation=cv2.INTER_NEAREST)
        seg_crop = seg640[0:nh, 0:nw]
        seg_ori = cv2.resize(seg_crop, (ori_w, ori_h),
                             interpolation=cv2.INTER_NEAREST)
    seg_vis = overlay_seg(img, seg_ori)

    # ---- bevocc 可视化：BEV 图（图例单独存）与原图并排 ----
    bev_color = colorize(bev_map, BEV_PALETTE, ignore=255,
                         ignore_color=BEV_IGNORE_COLOR)
    bev_big = cv2.resize(bev_color, (H, H), interpolation=cv2.INTER_NEAREST)
    img_show = mmcv.imresize(img, (H, int(H * ori_h / ori_w)))
    canvas_h = max(img_show.shape[0], H)
    canvas = np.full((canvas_h, H * 2 + 6, 3), 230, dtype=np.uint8)
    canvas[:img_show.shape[0], :H] = img_show
    canvas[:H, H + 6:] = bev_big

    # 同时返回原始 pred 图（96x160 / 64x64），供逐类 IoU 统计
    return name, img, seg_vis, canvas, seg_map, bev_map


def main():
    args = parse_args()
    set_multi_processing(distributed=False)
    cfg = Config.fromfile(args.config)
    mkdir_or_exist(args.output_dir)

    print(f'[inference] build model from {args.config} + {args.checkpoint}')
    model = build_model(cfg, args.checkpoint, args.device)
    cams = load_cams(args.input_dir)
    gt_map = build_gt_map(cfg) if args.compare_gt else {}
    print(f'[inference] cams entries: {len(cams)}')

    # 图例（固定信息，单独存放，不重复叠加到每张图）
    cv2.imwrite(osp.join(args.output_dir, 'legend_seg.png'),
                make_legend(SEG_PALETTE, SEG_NAMES, SEG_IGNORE_COLOR,
                            'ignore', title='Segmentation (14 classes)'))
    cv2.imwrite(osp.join(args.output_dir, 'legend_bevocc.png'),
                # BEVOCC 无 ignore 类，不追加 ignore 色块（否则图例末尾会
                # 多出一个与 unknown 重复的色块）
                make_legend(BEV_PALETTE, BEV_NAMES, None, None,
                            title=f'BEV Occupancy ({BEV_NUM_CLASSES} classes)'))

    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    img_files = []
    for ext in exts:
        img_files += glob.glob(osp.join(args.input_dir, '**', ext),
                               recursive=True)
    img_files = sorted(set(p for p in img_files if not p.endswith('.json')))
    print(f'[inference] 发现 {len(img_files)} 张图片')

    # 逐类 IoU 统计：dataset -> list[每样本 per-class stats]（仅 --compare-gt 时）
    seg_results = defaultdict(list)
    bev_results = defaultdict(list)

    for p in img_files:
        ret = infer_one(model, p, cams, tuple(args.img_size), args.device)
        if ret is None:
            print(f'  !! 读取失败: {p}')
            continue
        name, img, seg_vis, bev_vis, seg_map, bev_map = ret
        cv2.imwrite(osp.join(args.output_dir, f'{name}_seg.png'), seg_vis)
        cv2.imwrite(osp.join(args.output_dir, f'{name}_bevocc.png'), bev_vis)
        saved = [f'{name}_seg.png', f'{name}_bevocc.png']

        # GT 对比 + 逐类 IoU 统计（可选）
        if args.compare_gt and name in gt_map:
            entry = gt_map[name]
            if 'seg_path' in entry:
                seg_gt = load_seg_gt(entry, img.shape[:2])
                if seg_gt is not None:
                    cv2.imwrite(osp.join(args.output_dir,
                                         f'{name}_seg_gt.png'),
                                overlay_seg(img, seg_gt))
                    saved.append(f'{name}_seg_gt.png')
                # 与评测同口径：在模型分辨率(96x160, 右下 pad=255) 上统计
                gt96 = seg_gt_model_res(entry, img.shape[:2])
                if gt96 is not None:
                    seg_results[entry['dataset']].append(
                        RGBSegMetric._per_class_stats(
                            torch.as_tensor(seg_map), torch.as_tensor(gt96),
                            SEG_NUM_CLASSES, IGNORE_INDEX))
            if 'bev_path' in entry:
                occ = cv2.imread(entry['bev_path'], cv2.IMREAD_UNCHANGED)
                if occ is not None:
                    # 原始 GT 是 12 类，映射为缩减后 10 类（与训练/预测同口径）
                    occ = map_bev_labels(occ)
                    H = args.img_size[1]
                    bev_gt_color = colorize(
                        occ.astype(np.int64), BEV_PALETTE, ignore=255,
                        ignore_color=BEV_IGNORE_COLOR)
                    bev_gt_big = cv2.resize(
                        bev_gt_color, (H, H),
                        interpolation=cv2.INTER_NEAREST)
                    img_show = mmcv.imresize(
                        img, (H, int(H * img.shape[0] / img.shape[1])))
                    ch = max(img_show.shape[0], H)
                    canvas = np.full((ch, H * 2 + 6, 3), 230, dtype=np.uint8)
                    canvas[:img_show.shape[0], :H] = img_show
                    canvas[:H, H + 6:] = bev_gt_big
                    cv2.imwrite(osp.join(args.output_dir,
                                         f'{name}_bevocc_gt.png'), canvas)
                    saved.append(f'{name}_bevocc_gt.png')
                    bev_results[entry['dataset']].append(
                        BEVOCCMetric._per_class_stats(
                            torch.as_tensor(bev_map),
                            torch.as_tensor(occ.astype(np.int64)),
                            BEV_NUM_CLASSES, IGNORE_INDEX))
        print('  saved ' + ' / '.join(saved))

    # ---- 逐类 IoU / mIoU（与评测同口径：present_only=True） ----
    if args.compare_gt:
        lines = []
        print('\n===== 逐类 IoU / mIoU（present_only=True，与评测同口径）=====')
        for ds in sorted(seg_results):
            m = RGBSegMetric(num_classes=SEG_NUM_CLASSES,
                             ignore_index=IGNORE_INDEX,
                             class_names=SEG_NAMES,
                             present_only=True)
            out = m.compute_metrics(seg_results[ds])
            line = (f'[{ds} seg] ' + '  '.join(
                f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                for k, v in out.items()))
            print(line)
            lines.append(line)
        for ds in sorted(bev_results):
            m = BEVOCCMetric(num_bev_occ_classes=BEV_NUM_CLASSES,
                             ignore_index=IGNORE_INDEX,
                             class_names=BEV_NAMES,
                             present_only=True)
            out = m.compute_metrics(bev_results[ds])
            line = (f'[{ds} bevocc] ' + '  '.join(
                f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                for k, v in out.items()))
            print(line)
            lines.append(line)
        with open(osp.join(args.output_dir, 'metrics.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'[inference] 逐类 IoU 已写入 {osp.join(args.output_dir, "metrics.txt")}')

    print(f'[inference] 完成，输出到 {args.output_dir}')


if __name__ == '__main__':
    main()
