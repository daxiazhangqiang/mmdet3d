# ------------------------------------------------------------------------
# BEVOCC/seg 多任务模型离线评测 + 可视化脚本（模仿 tools/test.py）
#
# 用法::
#     python projects/BEVOCC/tools/test.py \
#         projects/BEVOCC/configs/bevocc_seg_overfit.py \
#         work_dirs/bevocc_seg_overfit_kr/epoch_300.pth \
#         --show-dir vis \
#         [--vis-only N] [--max-vis-samples N] [--out metrics.json] [--device cuda]
#
# 输出目录（简化，只有两个可选参数）：
#   - 运行后自动创建实验文件夹：work_dirs/<config basename>/<timestamp>/
#     （如 projects/BEVOCC/configs/bevocc_seg_overfit.py ->
#      ./work_dirs/bevocc_seg_overfit/20260831_153605/）。
#   - --show-dir：保存可视化图像。传**相对路径**时放到实验文件夹下
#     （如 vis -> .../<timestamp>/vis），传绝对路径则直接用。
#   - --out：评测指标 json。不传默认实验文件夹/metrics.json；传相对路径同样
#     放到实验文件夹下。
#
# 功能：
#   1. 对 config 中 test_dataloader 的数据做**离线评测**（走标准 evaluator，
#      MultiDatasetsEvaluatorExt + 各数据集 metric，输出逐类 IoU / mIoU，与
#      tools/test.py 完全同口径，也即与训练在线 val 的结果一致）。
#   2. --show-dir：可视化 test_dataloader 数据（预测）。每个数据集可视化哪些
#      head 的输出由 model.dataset_head_map 决定（predict 只跑该数据集映射的
#      head，因此 data_samples 上只会有对应的 pred_* 字段，按字段分发）：
#        - SUNRGBD (flag 0, head 0 seg)  : pred_seg_map 叠加到原图
#        - COCO    (flag 1, head 0 seg)  : pred_seg_map 叠加到原图，但只显示
#          监督的 person/dog/cat(11/12/13)，其余类别置 ignore(255)
#        - ScanNet (flag 2, head 1 bevocc): 只输出 pred_bev_occ 的 BEV 图，
#          不叠加到原图
#
# 与 tools/test.py 的差异：tools/test.py 用 Runner + Det3DVisualizationHook 走
# 通用 3D 可视化；本脚本针对 seg/bevocc 多任务头自定义可视化，评测部分复用
# 同一套 evaluator/metric，保证指标一致。
# ------------------------------------------------------------------------
import argparse
import json
import os.path as osp
import random
import time

import cv2
import numpy as np
import torch
import mmcv

from mmengine.config import Config, DictAction
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint
from mmengine.utils import mkdir_or_exist
from mmengine.utils.dl_utils import set_multi_processing

from projects.BEVOCC.tools.inference import (
    _DS_SHORT, BEV_IGNORE_COLOR, BEV_NAMES, BEV_PALETTE, SEG_IGNORE_COLOR,
    SEG_NAMES, SEG_PALETTE, colorize, letterbox_resize, make_legend)
from projects.BEVOCC.bevocc.bev_classes import BEVOCC_UNKNOWN_COLOR
from projects.BEVOCC.tools.datasets_processor.check_bevocc_pipeline import project_bev_to_img

# ---- 静态 vs 动态分割可视化配置（sepheads：head0 静态 11 类 / head1 动态 4 类）
# COCO dynamic4 动态头独立 4 类：0=背景, 1=person, 2=cat, 3=dog。
# person/cat/dog 沿用 SUNRGBD 14 类里的对应颜色（黄/青/沙棕），背景中性深灰。
DYNAMIC_NAMES = ('background', 'person', 'cat', 'dog')
DYNAMIC_PALETTE = [(60, 60, 60), (235, 220, 0), (0, 220, 150), (222, 184, 135)]


def _seg_vis_config(ds_name):
    """按子数据集返回 (palette, 需上色的类别集合或 None)。

    - SUNRGBDSegDataset（静态 head0，11 类 0~10）：全部上色（None=所有类），
      配色取 SUNRGBD 14 类调色板（floor..others 与训练/GT 一套颜色）。
    - COCODynamicDataset（动态 head1，4 类 0~3）：只对 person/cat/dog(1/2/3)
      上色叠加，背景(0) 不上色保持原图透明——便于看动态障碍物是否越界/漏检。
    """
    if ds_name == 'COCODynamicDataset':
        return DYNAMIC_PALETTE, {1, 2, 3}
    return SEG_PALETTE, None


def _overlay_seg_sel(img, seg_ori, palette, shown=None, alpha=0.6):
    """把原图尺寸 seg_ori 按 palette 上色并半透明叠加到原图。

    shown：要上色的类别集合；未选类别像素保持原图（透明）。None=所有类别。
    """
    color = np.zeros(img.shape, dtype=np.uint8)
    for c in (shown if shown is not None else range(len(palette))):
        if 0 <= c < len(palette):
            mask = seg_ori == c
            if mask.any():
                color[mask] = np.asarray(palette[c])[::-1]  # RGB -> BGR
    return cv2.addWeighted(img, 1 - alpha, color, alpha, 0)


IMG_W, IMG_H = 640, 384  # 与训练输入一致（若 config 不同可用 --img-size 覆盖）


def parse_args():
    parser = argparse.ArgumentParser(description='BEVOCC/seg 离线评测 + 可视化')
    parser.add_argument('config', help='test config 路径')
    parser.add_argument('checkpoint', help='权重 pth')
    parser.add_argument('--show-dir', default=None,
                        help='可视化输出目录；相对路径放到 '
                        'work_dirs/<config名>/<timestamp>/ 实验文件夹下')
    parser.add_argument('--max-vis-samples', type=int, default=None,
                        help='每个数据集最多可视化 N 个样本（当 test_dataloader '
                        '为 BalanceConcatDataset 等合并数据集时，每个子数据集 '
                        '各自可视化 N 张，按 metainfo["dataset_name"] 计数）。'
                        '不传则可视化全部样本。仅限制可视化，评测仍跑完整验证集）')
    parser.add_argument('--vis-only', type=int, default=None,
                        help='【快速可视化】只可视化每个数据集前 N 个样本的推理'
                        '结果，不跑完整验证集评测（适合只想看几张效果）。'
                        'BalanceConcatDataset 为整段拼接顺序，这里直接按子数据集'
                        '取前 N 张，只推理 N x 数据集数 张。未指定 --show-dir 时'
                        '默认输出到实验文件夹/vis。')
    parser.add_argument('--vis-rand', type=int, default=None,
                        help='【随机快速可视化】每个数据集随机抽 N 个样本推理'
                        '可视化，不跑完整评测（想覆盖多样场景时用；ScanNet 按'
                        '顺序取会只落在开头几个 scene）。与 --vis-only 二选一；'
                        '先按 (--seed + 子数据集序号) 洗牌再抽前 N，可复现。'
                        '未指定 --show-dir 时默认输出到实验文件夹/vis。')
    parser.add_argument('--seed', type=int, default=2026,
                        help='--vis-rand 随机抽样种子（默认 2026）')
    parser.add_argument('--out', default=None,
                        help='评测指标 json 路径（默认实验文件夹/metrics.json；'
                        '相对路径放到实验文件夹下）')
    parser.add_argument('--img-size', nargs=2, type=int, default=[IMG_W, IMG_H],
                        help='模型输入 (W, H)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--merge-bevocc-classes', action='store_true',
        help='把旧 12 类 checkpoint 的 BEVOCC head 输出层合并为新的 10 类 '
        '(empty+floor->floor, ceiling+wall->wall)，用于在缩减后类别上直接评估 '
        '旧权重（不重新训练）')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='覆盖 config 的键值对，格式 key=value，如 '
        'test_dataloader.dataset.datasets.0.indices=5')
    return parser.parse_args()


def _load_with_merged_bevocc(model, checkpoint, device):
    """加载旧 12 类 checkpoint 并把它合并为新的 10 类 BEVOCC head。"""
    from projects.BEVOCC.bevocc.ckpt_utils import load_ckpt_merge_bevocc
    merged = load_ckpt_merge_bevocc(model, checkpoint)
    if not merged:
        print('[merge] 未找到旧通道 BEVOCC head，跳过合并（按原样加载）')


def build_model(cfg, checkpoint, device, merge_bevocc=False):
    from mmengine.utils import import_modules_from_strings
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet3d')
    from mmdet3d.registry import MODELS
    model = MODELS.build(cfg.model)
    if merge_bevocc:
        _load_with_merged_bevocc(model, checkpoint, device)
    else:
        load_checkpoint(model, checkpoint, map_location=device, strict=True)
    model.eval()
    model.to(device)
    return model


def seg_back_to_ori(pred, ori_shape, img_size=(IMG_W, IMG_H)):
    """把模型分辨率(96x160) seg 预测按训练 letterbox(右下 pad) 还原到原图尺寸。

    训练 ResizeSeg(keep_ratio=True) 内容在左上 [0:nh, 0:nw]、右下 pad(255)，
    回切取左上内容区再放大到原图。返回与原图同尺寸的 int64 标签图。
    """
    W, H = img_size
    ori_h, ori_w = ori_shape
    sf = min(W / ori_w, H / ori_h)
    nw, nh = int(round(ori_w * sf)), int(round(ori_h * sf))
    seg640 = cv2.resize(pred.astype(np.uint8), (W, H),
                        interpolation=cv2.INTER_NEAREST)
    seg_crop = seg640[0:nh, 0:nw]
    return cv2.resize(seg_crop, (ori_w, ori_h),
                      interpolation=cv2.INTER_NEAREST).astype(np.int64)


def _bev_overlay_on_ori(bev, img, meta, palette):
    """把 pred BEV 格投影叠加到原始图像（Z=0 地面平面）。

    由缩放后内参 + scale_factor 恢复原始内参；外参 lidar2cam=inv(cam2ego)，
    格中心 = 网格偏移 g（ego 系，勿加 voxel_origin）。
    """
    K = np.asarray(meta['cam2img'][0], np.float64)[:3, :3]
    sf = np.asarray(meta.get('scale_factor', [1, 1, 1, 1]), np.float64)
    K_ori = K @ np.diag([1.0 / sf[0], 1.0 / sf[1], 1.0])
    l2c = np.asarray(meta['lidar2cam'][0], np.float64)
    vo = np.asarray(meta['voxel_origin'], np.float64)
    vs = float(meta['voxel_size'])
    return project_bev_to_img(bev, img, K_ori, l2c, vo, vs, palette, z=0.0)


def _resolve_bev_meta(test_dataloader, model):
    """从 test 数据集的 BEVOCC 子数据集解析 (palette, names)，并保证覆盖
    BEVOCC head 的全部输出通道（10 或 11 类；unknown 用灰，避免显示成黑）。"""
    bev_palette = list(BEV_PALETTE)
    bev_names = list(BEV_NAMES)
    dss = getattr(test_dataloader.dataset, 'datasets', None)
    if dss:
        for ds_ in dss:
            if 'BEVOCC' in type(ds_).__name__:
                meta = ds_.metainfo
                bev_palette = list(meta.get('palette', BEV_PALETTE))
                bev_names = list(meta.get('classes', BEV_NAMES))
                break
    # 兜底：head 输出通道数 > 调色板长度时，补 unknown 灰，避免类别显示成黑。
    # BEVOCC head 是带 num_bev_occ_classes 属性的那个（可能不是 bbox_heads[1]）。
    n_cls = None
    for h in model.bbox_heads:
        if hasattr(h, 'num_bev_occ_classes'):
            n_cls = h.num_bev_occ_classes
            break
    while len(bev_palette) < (n_cls or len(bev_palette)):
        bev_palette.append(BEVOCC_UNKNOWN_COLOR)
        bev_names.append('unknown')
    return bev_palette, bev_names


def visualize_sample(model, ds, show_dir, img_size=(IMG_W, IMG_H),
                     bev_palette=None, bev_names=None):
    """可视化单个 data_sample 对应 head 的输出。返回保存的文件名。

    多 head 架构下不再按 head 编号分发：predict() 只跑该数据集映射的 head，
    data_sample 上只有该 head 写入的一个 pred_* 字段，按字段分发即可——
      pred_seg_map（静态 head0 与动态 head1 的 RGBSegHead 都写它）-> 叠加原图；
      pred_bev_occ（BEVOCCHead）-> BEV 图 + Z=0 地面投影叠加。
    """
    if bev_palette is None:
        bev_palette = BEV_PALETTE
    if bev_names is None:
        bev_names = BEV_NAMES
    ds_name = ds.metainfo.get('dataset_name', '')
    img_path = ds.metainfo.get('img_path', '')
    name = osp.splitext(osp.basename(img_path))[0]
    short = _DS_SHORT.get(ds_name, ds_name)
    # ScanNet 各 scene 的帧号同名（如 scene0000_00/00018 与 scene0002_01/00018
    # 是不同图像），文件名带父目录(scene)前缀消歧，避免输出互相覆盖。
    if ds_name == 'BEVOCCScanNetDataset':
        _parent = osp.basename(osp.dirname(img_path))
        if _parent:
            name = f'{_parent}_{name}'
    saved = []

    if hasattr(ds, 'pred_seg_map'):
        # ---- 语义分割（静态 head0 / 动态 head1 都写 pred_seg_map）：叠加原图 ----
        seg = ds.pred_seg_map.long().cpu().numpy()  # (96, 160)
        img = mmcv.imread(img_path)
        if img is not None:
            ori_h, ori_w = img.shape[:2]
            seg_ori = seg_back_to_ori(seg, (ori_h, ori_w), img_size)
            palette, shown = _seg_vis_config(ds_name)
            vis = _overlay_seg_sel(img, seg_ori, palette, shown)
            out = osp.join(show_dir, f'{short}_{name}_seg.png')
            cv2.imwrite(out, vis)
            saved.append(osp.basename(out))
    if hasattr(ds, 'pred_bev_occ'):
        # ---- BEV 2D OCC：原始尺寸(64x64)彩色图 + 叠加到原图 ----
        bev = ds.pred_bev_occ.long().cpu().numpy()  # (64, 64)
        color = colorize(bev, bev_palette, ignore=255,
                         ignore_color=BEV_IGNORE_COLOR)
        out = osp.join(show_dir, f'{short}_{name}_bevocc.png')
        cv2.imwrite(out, color)
        saved.append(osp.basename(out))
        img = mmcv.imread(img_path)
        if img is not None:
            ovl = _bev_overlay_on_ori(bev, img, ds.metainfo, bev_palette)
            out2 = osp.join(show_dir, f'{short}_{name}_bevocc_ovl.png')
            cv2.imwrite(out2, ovl)
            saved.append(osp.basename(out2))
    return saved


def _run_vis_only(model, test_dataloader, show_dir, args,
                  bev_palette, bev_names, n, rand=False, seed=2026):
    """只可视化每个数据集 N 个样本，不跑完整验证集评测（快速）。

    BalanceConcatDataset + DistributedMultiSourceSampler(shuffle=False) 是"整段
    拼接"顺序（先全 SUNRGBD 再 COCO 再 ScanNet），直接遍历 dataloader 会退化
    成几乎全量推理。因此这里按子数据集分别取样本直接推理，并手动补上
    dataset_name/dataset_flag（与 BalanceConcatDataset.__getitem__ 的写入一致，
    否则 dataset_head_map 分发会出错）。rand=True 时按 (seed + 子数据集序号)
    洗牌后取前 N 张（随机多样，ScanNet 不会只落在开头的几个 scene）。
    """
    dsf = getattr(test_dataloader.dataset, 'dataset_flag', None)
    if dsf and 'dataset_name' in dsf:
        sub_datasets = test_dataloader.dataset.datasets
        for k, (sub_ds, sub_name) in enumerate(
                zip(sub_datasets, dsf['dataset_name'])):
            flag = dsf['dataset_flag'][k]
            order = list(range(len(sub_ds)))
            if rand:
                random.Random(seed + k).shuffle(order)
            count = 0
            for i in order:
                if count >= n:
                    break
                sample = sub_ds[i]
                sample['data_samples'].set_metainfo(
                    {'dataset_name': sub_name, 'dataset_flag': flag})
                data = test_dataloader.collate_fn([sample])
                with torch.no_grad():
                    outputs = model.test_step(data)
                for ds in outputs:
                    saved = visualize_sample(model, ds, show_dir,
                                             tuple(args.img_size),
                                             bev_palette, bev_names)
                    if saved:
                        count += 1
                        print(f'  [{sub_name} {count}/{n}] '
                              + ' / '.join(saved))
    else:
        # 非合并数据集：直接遍历 dataloader（rand 时无子数据集可洗牌，仍按
        # 顺序取前 N 张），满 N 张即停
        count = 0
        for idx, data in enumerate(test_dataloader):
            if count >= n:
                break
            with torch.no_grad():
                outputs = model.test_step(data)
            for ds in outputs:
                saved = visualize_sample(model, ds, show_dir,
                                         tuple(args.img_size),
                                         bev_palette, bev_names)
                if saved:
                    count += 1
                    print(f'  [{idx} {count}/{n}] ' + ' / '.join(saved))


def main():
    args = parse_args()
    set_multi_processing(distributed=False)
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # 实验文件夹：work_dirs/<config basename>/<timestamp>（离线脚本自建）
    base = osp.splitext(osp.basename(args.config))[0]
    exp_dir = osp.join('./work_dirs', base, time.strftime('%Y%m%d_%H%M%S'))
    mkdir_or_exist(exp_dir)

    # 可视化目录：相对路径放到 exp_dir 下，绝对路径直接用
    # （--vis-only 未指定 --show-dir 时默认输出到 exp_dir/vis）
    show_dir = None
    if args.show_dir or args.vis_only or args.vis_rand:
        _sd = args.show_dir or 'vis'
        show_dir = (_sd if osp.isabs(_sd) else osp.join(exp_dir, _sd))
        mkdir_or_exist(show_dir)

    # 指标 json：默认 exp_dir/metrics.json；相对路径也放到 exp_dir 下
    out = args.out
    if out is None:
        out = osp.join(exp_dir, 'metrics.json')
    elif not osp.isabs(out):
        out = osp.join(exp_dir, out)
    mkdir_or_exist(osp.dirname(osp.abspath(out)))

    print(f'[test] build model from {args.config} + {args.checkpoint}')
    model = build_model(cfg, args.checkpoint, args.device,
                        args.merge_bevocc_classes)

    print('[test] build test_dataloader')
    test_dataloader = Runner.build_dataloader(cfg.test_dataloader)

    # ---------------- 离线评测（复用与 tools/test.py 相同的 evaluator） ----------------
    evaluator = None
    if args.vis_only is None and args.vis_rand is None:
        from mmdet3d.registry import EVALUATOR
        evaluator = EVALUATOR.build(cfg.test_evaluator)
        evaluator.dataset_meta = test_dataloader.dataset.metainfo

    # BEV 类别/配色（10 或 11 类，含 unknown；避免 unknown 显示成黑）
    bev_palette, bev_names = _resolve_bev_meta(test_dataloader, model)

    # 图例（固定信息，单独存放）
    if show_dir:
        # 静态分割图例：SUNRGBD 前 11 类（floor..others = head0 输出 0~10）
        cv2.imwrite(osp.join(show_dir, 'legend_seg.png'),
                    make_legend(SEG_PALETTE[:11], SEG_NAMES[:11],
                                None, None,
                                title='Static Seg (11 classes)'))
        # 动态分割图例（COCO dynamic4 = head1：0=背景/1=person/2=cat/3=dog）
        cv2.imwrite(osp.join(show_dir, 'legend_dyn_seg.png'),
                    make_legend(DYNAMIC_PALETTE, DYNAMIC_NAMES, None, None,
                                title='Dynamic Seg (4 classes)'))
        cv2.imwrite(osp.join(show_dir, 'legend_bevocc.png'),
                    # BEVOCC 无 ignore 类（ignore_index=-100），不追加 ignore
                    # 色块，否则图例末尾会出现与真实 unknown(10) 重复的
                    # "11 unknown"。
                    make_legend(bev_palette, bev_names, None, None,
                                title=f'BEV Occupancy ({len(bev_names)} classes)'))

    # ---------------- vis-only / vis-rand：只可视化 N 张/数据集，不跑完整评测 ----------------
    if args.vis_only is not None or args.vis_rand is not None:
        n = args.vis_only if args.vis_only is not None else args.vis_rand
        _run_vis_only(model, test_dataloader, show_dir, args,
                      bev_palette, bev_names, n,
                      rand=(args.vis_rand is not None), seed=args.seed)
        mode = 'vis-rand' if args.vis_rand is not None else 'vis-only'
        print(f'[test] {mode} 完成：每个数据集可视化 {n} 张'
              f'（未跑完整验证集评测）')
        return

    print(f'[test] 评测样本总数: {len(test_dataloader.dataset)}')
    print(f'[test] 实验文件夹: {exp_dir}')
    # --max-vis-samples：按 dataset_name 计数（每个子数据集各 N 张）
    vis_count = {}
    for idx, data in enumerate(test_dataloader):
        with torch.no_grad():
            outputs = model.test_step(data)
        evaluator.process(data_samples=outputs, data_batch=data)
        if show_dir:
            for ds in outputs:
                ds_name = ds.metainfo.get('dataset_name',
                                          f"flag{ds.metainfo.get('dataset_flag', 0)}")
                if (args.max_vis_samples is not None
                        and vis_count.get(ds_name, 0) >= args.max_vis_samples):
                    continue  # 该数据集已达 N 张，跳过可视化（评测不受影响）
                saved = visualize_sample(model, ds, show_dir,
                                         tuple(args.img_size),
                                         bev_palette, bev_names)
                if saved:
                    vis_count[ds_name] = vis_count.get(ds_name, 0) + 1
                    print(f'  [{idx}] saved ' + ' / '.join(saved))

    metrics = evaluator.evaluate(len(test_dataloader.dataset))
    print('\n===== 评测结果 =====')
    for k, v in metrics.items():
        print(f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}')
    if out:
        mkdir_or_exist(osp.dirname(osp.abspath(out)))
        with open(out, 'w') as f:
            json.dump({k: (round(v, 6) if isinstance(v, float) else v)
                       for k, v in metrics.items()}, f, indent=2)
        print(f'[test] 指标已写入 {out}')
    print('[test] 完成')


if __name__ == '__main__':
    main()
