# ------------------------------------------------------------------------
# 检查 BEVOCC 训练管线：加载 train_dataloader 的 pipeline 数据 + 原始标注，
# 把「GT(原始)」和「Pipeline」的对比图拼接到一张图，便于核对管线是否正确。
#
# 用法::
#     python projects/BEVOCC/tools/check_bevocc_pipeline.py \
#         [--config projects/BEVOCC/configs/bevocc_seg_overfit.py] \
#         [--checkpoint work_dirs/xxx/epoch_300.pth] \
#         [--out-dir work_dirs/check_bevocc_pipeline] \
#         [--max-samples 20]
#
# 对 config 中 train_dataloader 里属于 BEVOCC（ScanNet，dataset_flag=2）的样本：
#   1) {name}_bevmap.png：只对比 [64x64] 的两张 BEV 语义图（不加文字，图太小）。
#      **左 = pipeline bev_occ，右 = 原始 BEV GT**。
#   2) {name}_proj.png：验证「原图缩放后相机内参修正是否正确」。
#      - **GT 面板**：原始 BEV GT 用**原始内参**投到**原始图像**(1296x968)，再
#        缩放到 pipeline 尺寸显示；
#      - **Pipeline 面板**：pipeline 的 bev_occ 用**缩放后内参**（ResizeBEVOCC
#        修正过的 cam2img）投到 **pipeline 缩放图像**(514x384)。
#      两面板同尺寸并排：若内参修正正确，同一 BEV 格投影到两图应落在相同位置。
#      投影外参用 cam2ego（lidar2cam = inv(cam2ego)，ego=voxel 标注系，原点
#      voxel_origin），BEV 格坐标 = voxel_origin + ((ix+0.5)*vs, (iy+0.5)*vs, Z)，
#      **Z 恒为 0**。可选传 --checkpoint 追加 Pred 面板（pred 投到缩放图）。
#   图像上的文字一律用英文（OpenCV 默认字体不含中文）。
#
# 说明：pipeline 的 bev_occ 与原始 BEV GT PNG 同源（LoadBEVOCCAnnotations 读
# 同一文件），脚本会打印两者是否逐像素一致，作为管线正确性 sanity check。
# ------------------------------------------------------------------------
import argparse
import os.path as osp

import cv2
import numpy as np
import torch

from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.utils import mkdir_or_exist

from projects.BEVOCC.tools.inference import (
    BEV_IGNORE_COLOR, BEV_PALETTE, colorize)
from projects.BEVOCC.bevocc.bev_classes import map_bev_labels

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    parser = argparse.ArgumentParser(description='检查 BEVOCC 训练管线')
    parser.add_argument(
        '--config',
        default='projects/BEVOCC/configs/bevocc_seg_overfit.py',
        help='config 路径（取其 train_dataloader 的 bevocc 设置）')
    parser.add_argument('--checkpoint', default=None,
                        help='模型权重 pth（可选，用于 pred 投影）')
    parser.add_argument(
        '--merge-bevocc-classes', action='store_true',
        help='把旧 12 类 checkpoint 的 BEVOCC head 合并为新的 10 类 '
        '(empty+floor->floor, ceiling+wall->wall)，用于在缩减后类别上直接评估 '
        '旧权重（配合 --checkpoint 使用）')
    parser.add_argument(
        '--out-dir',
        default='work_dirs/check_bevocc_pipeline',
        help='对比图输出文件夹')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='最多处理多少个 BEVOCC 样本（默认全部）')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def build_model(cfg, checkpoint, device, merge_bevocc=False):
    from mmengine.utils import import_modules_from_strings
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet3d')
    from mmdet3d.registry import MODELS
    model = MODELS.build(cfg.model)
    if merge_bevocc:
        from projects.BEVOCC.bevocc.ckpt_utils import load_ckpt_merge_bevocc
        merged = load_ckpt_merge_bevocc(model, checkpoint)
        if not merged:
            print('[merge] 未找到旧通道 BEVOCC head，跳过合并（按原样加载）')
    else:
        load_checkpoint(model, checkpoint, map_location=device, strict=True)
    model.eval()
    model.to(device)
    return model


def build_bevmap_canvas(panels):
    """并排多张 [64x64] BEV 语义图（GT|Pipeline|Pred，与 proj 顺序一致），带小标题。

    panels: list[(title: str, bev_c: np.ndarray)]，bev_c 为 64x64 上色图。
    """
    gap, label_h = 8, 20
    bh, bw = panels[0][1].shape[:2]  # 64, 64
    n = len(panels)
    W = n * bw + (n + 1) * gap
    H = label_h + bh + gap
    canvas = np.full((H, W, 3), 230, dtype=np.uint8)
    for i, (title, bev_c) in enumerate(panels):
        x = (i + 1) * gap + i * bw
        cv2.putText(canvas, title, (x, label_h - 6), _FONT, 0.4, (0, 0, 0), 1,
                    cv2.LINE_AA)
        canvas[label_h:label_h + bh, x:x + bw] = bev_c
    return canvas


def build_proj_canvas(panels, name):
    """多个同尺寸面板水平并排；标题用英文（OpenCV 默认字体不含中文）。

    panels: list[(title: str, img: np.ndarray)]，所有 img 尺寸一致。
    """
    gap, label_h = 8, 26
    h, w = panels[0][1].shape[:2]
    n = len(panels)
    W = n * w + (n + 1) * gap
    H = label_h + h + label_h + gap
    canvas = np.full((H, W, 3), 230, dtype=np.uint8)
    for i, (title, img) in enumerate(panels):
        x = (i + 1) * gap + i * w
        cv2.putText(canvas, title, (x, label_h - 8), _FONT, 0.55, (0, 0, 0), 1,
                    cv2.LINE_AA)
        canvas[label_h:label_h + h, x:x + w] = img
    return canvas


def project_bev_to_img(bev, img, cam2img, lidar2cam, voxel_origin, voxel_size,
                       palette, z=0.0):
    """把 BEV 语义格投影到图像（z 为世界 Z，默认 0.0=地面，与 v2 一致）。

    BEV 格 (iy,ix) 的 ego 坐标 = ((ix+0.5)*vs, (iy+0.5)*vs, z - voxel_origin[2])；
    用 lidar2img = cam2img @ lidar2cam（lidar2cam = inv(cam2ego)）投影到像素。
    注意：lidar2cam=inv(cam2ego) 的 ego 系已含 -voxel_origin 平移，格中心只取
    网格偏移 g，**不能再加 voxel_origin**（否则等于世界坐标重复平移，整体偏上）。
    cam2img 传原始内参（投影到原图 1296x968）。画 floor(0)（半径 2）和障碍
    (1~9)（半径 3），unknown(255) 跳过。
    """
    lidar2img = np.asarray(cam2img, np.float64) @ np.asarray(
        lidar2cam, np.float64)[:3, :]
    vo = np.asarray(voxel_origin, np.float64)
    vs = float(voxel_size)
    ez = z - vo[2]  # 世界 Z -> ego Z
    drawn = img.copy()
    NY, NX = bev.shape
    for iy in range(NY):
        for ix in range(NX):
            c = int(bev[iy, ix])
            if c == 255:  # unknown 跳过（floor/障碍全部画出，地面有锚点）
                continue
            ex = (ix + 0.5) * vs
            ey = (iy + 0.5) * vs
            p = lidar2img @ np.array([ex, ey, ez, 1.0])
            if p[2] <= 0:
                continue
            u, v = int(p[0] / p[2]), int(p[1] / p[2])
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                col = palette[c] if c < len(palette) else (0, 255, 0)
                cv2.circle(drawn, (u, v), 2 if c == 0 else 3,
                           tuple(int(x) for x in col)[::-1], -1)  # RGB->BGR
    return drawn


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet3d')
    mkdir_or_exist(args.out_dir)

    # 1) 取 train_dataloader 里 ScanNet(BEVOCC) 子数据集配置（含完整 bev train pipeline）
    from mmdet.registry import DATASETS as DET_DATASETS
    scannet_cfg = cfg.train_dataloader.dataset.datasets[2]
    scannet_ds = DET_DATASETS.build(scannet_cfg)
    print(f'[check_bevocc_pipeline] ScanNet 样本数: {len(scannet_ds)}')

    # 模型（可选，用于 pred 投影）
    model = None
    if args.checkpoint:
        print(f'[check_bevocc_pipeline] build model from {args.checkpoint}')
        model = build_model(cfg, args.checkpoint, args.device,
                            args.merge_bevocc_classes)

    count = 0
    identical = 0
    for i in range(len(scannet_ds)):
        info = scannet_ds.get_data_info(i)     # 原始标注路径 + 外参/网格
        data = scannet_ds[i]                   # pipeline 处理后的数据
        name = osp.splitext(osp.basename(info['img_path']))[0]

        # ---- Pipeline 侧 ----
        dss = data['data_samples']
        ds = dss[0] if isinstance(dss, (list, tuple)) else dss
        pip_bev = ds.bev_occ.numpy()  # (64,64)
        imgs = data['inputs'].get('img', data['inputs'].get('imgs'))
        img_t = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
        pip_img = (img_t.cpu().numpy().transpose(1, 2, 0)
                   if img_t.ndim == 3 and img_t.shape[0] == 3 else
                   img_t.cpu().numpy())  # pipeline 缩放图 (H,W,3) BGR

        # ---- GT 侧（原始标注）----
        orig_img = cv2.imread(info['img_path'])  # 1296x968 BGR
        orig_bev = cv2.imread(info['bev_occ_path'], cv2.IMREAD_UNCHANGED)  # 64x64
        if orig_img is None or orig_bev is None:
            print(f'  !! 读取原始标注失败: {name}')
            continue
        # 原始 GT 是 12 类，映射为缩减后 10 类（与 pipeline/模型同口径）
        orig_bev = map_bev_labels(orig_bev)

        # sanity: pipeline bev_occ 与原始 BEV GT 是否逐像素一致
        same = bool((pip_bev == orig_bev).all())
        identical += int(same)
        print(f'  [{name}] bev_occ与原始GT一致={same}')

        # ---- Pred（可选）：先算出来，供 bevmap / proj 复用 ----
        pred_bev = None
        if model is not None:
            dss_list = list(dss) if isinstance(dss, (list, tuple)) else [dss]
            # 直接迭代子数据集时无 dataset_flag（由 BalanceConcatDataset 设置），
            # MultiHeadDetector.predict 需要它选 head -> 手动补上（ScanNet=2）
            for sd in dss_list:
                sd.set_metainfo({'dataset_flag': 2})
            batch = {'inputs': {'img': [data['inputs']['img']]},
                     'data_samples': dss_list}
            with torch.no_grad():
                out = model.test_step(batch)
            pred_bev = out[0].pred_bev_occ.long().cpu().numpy()  # (64,64)

        # ---- 1) [64x64] 语义图并排（GT|Pipeline|Pred，与 proj 顺序一致）----
        bev_panels = [
            ('GT', colorize(orig_bev, BEV_PALETTE, ignore=255,
                            ignore_color=BEV_IGNORE_COLOR)),
            ('Pipeline', colorize(pip_bev, BEV_PALETTE, ignore=255,
                                  ignore_color=BEV_IGNORE_COLOR)),
        ]
        if pred_bev is not None:
            bev_panels.append(
                ('Pred', colorize(pred_bev, BEV_PALETTE, ignore=255,
                                  ignore_color=BEV_IGNORE_COLOR)))
        cv2.imwrite(osp.join(args.out_dir, f'{name}_bevmap.png'),
                    build_bevmap_canvas(bev_panels))

        # ---- 2) 投影：验证原图缩放后内参修正是否正确 ----
        # 外参：lidar2cam = inv(cam2ego)；网格：voxel_origin + 格坐标，Z=0
        lidar2cam = info['lidar2cam'][0]
        vo, vs = info['voxel_origin'], info['voxel_size']
        orig_cam2img = info['cam2img'][0]       # 原始内参
        scaled_cam2img = ds.metainfo['cam2img'][0]  # 管线缩放后的内参
        pip_h, pip_w = pip_img.shape[:2]

        # GT：原始内参 -> 原图，再缩放到 pipeline 尺寸便于并排对齐比较
        gt_proj = project_bev_to_img(orig_bev, orig_img, orig_cam2img,
                                     lidar2cam, vo, vs, BEV_PALETTE, z=0.0)
        gt_proj = cv2.resize(gt_proj, (pip_w, pip_h),
                             interpolation=cv2.INTER_LINEAR)
        # Pipeline：缩放后内参 -> pipeline 缩放图
        pip_proj = project_bev_to_img(pip_bev, pip_img, scaled_cam2img,
                                      lidar2cam, vo, vs, BEV_PALETTE, z=0.0)
        panels = [
            ('GT (original img, Z=0)', gt_proj),
            ('Pipeline (scaled img, Z=0)', pip_proj),
        ]

        # Pred（可选）：pred 投到缩放图，用缩放后内参
        if pred_bev is not None:
            pred_proj = project_bev_to_img(pred_bev, pip_img, scaled_cam2img,
                                           lidar2cam, vo, vs, BEV_PALETTE,
                                           z=0.0)
            panels.append(('Pred (scaled img, Z=0)', pred_proj))

        cv2.imwrite(osp.join(args.out_dir, f'{name}_proj.png'),
                    build_proj_canvas(panels, name))

        count += 1
        if args.max_samples and count >= args.max_samples:
            break

    print(f'[check_bevocc_pipeline] 完成：处理 {count} 个样本，'
          f'pipeline bev_occ 与原始 GT 一致 {identical}/{count}，'
          f'输出到 {args.out_dir}')


if __name__ == '__main__':
    main()
