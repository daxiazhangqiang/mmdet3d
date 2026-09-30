#!/usr/bin/env python
# ------------------------------------------------------------------------
# export_onnx_bevocc.py —— 导出 BEVOCC/seg 多任务模型为 ONNX（单输入、双输出）
#
# 用法::
#     python projects/BEVOCC/tools/export_onnx_bevocc.py \
#         --config projects/BEVOCC/configs/bevocc_seg_unknown_cls_full_120e.py \
#         --checkpoint work_dirs/bevocc_seg_unknown_cls_full_120e/best_*.pth \
#         --output model_bevocc.onnx
#
# 导出语义（与 onnx_export_cfg 一致）：
#   输入  input      : (B, 3, H, W)，为【已完成减均值/除方差归一化的 RGB 图像】
#                      即 x = (img_rgb - mean) / std（mean/std 取 config.data_preprocessor）
#                      不含 Det3DDataPreprocessor，归一化由外部调用方完成。
#   输出  seg_out    : (B, 14, H/4, W/4)  图像语义分割 logits
#   输出  bev_occ_out: (B, 11, 64, 64)    BEV 2D OCC logits
#   只包含 model 字段里的 backbone + FPN + 各 head。
#
#   ONNX 导出后默认用 onnx-simplifier 精简（--no-simplify 关闭）。
#
# 相机标定（两种导出模式）：
#   [固定] 默认：cam2img（内参）+ lidar2cam（外参）作为【常量】固化进 ONNX。
#      未提供时回退占位 pinhole + 单位外参，部署前必须用真实标定重新导出
#      （--cam2img / --lidar2cam），否则 BEV 几何是错的。
#   [动态] --dynamic-calib：相机参数【不】固化，改为一个运行时图输入
#      img2lidar : (B, 1, 4, 4) = inv(viewpad(cam2img) @ lidar2cam)
#      即【图像齐次点 -> BEV/ego 系】的 4x4 投影逆矩阵（宿主端每次按真机
#      标定算好后喂入，一次导出即可换相机，RKNN 无 Inverse 算子）。
#      导出时传入的占位 img2lidar 只定形状/类型，不影响语义。
# ------------------------------------------------------------------------
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from mmengine.config import Config, DictAction
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint
from mmengine.utils import import_modules_from_strings
from mmengine.utils.dl_utils import set_multi_processing

from mmdet3d.registry import MODELS

try:
    import onnxruntime as ort
except ImportError:
    ort = None


def build_fixed_img_metas(cam2img, lidar2cam, img_size=(384, 640)):
    """构造 BEVOCC head 需要的固定 img_metas（常量，会固化进 ONNX）。

    Args:
        cam2img (np.ndarray | list): 3x3 相机内参。
        lidar2cam (np.ndarray | list): 4x4 相机外参（lidar/ego -> 相机）。
        img_size (tuple): (H, W) 模型输入尺寸，默认 (384, 640)。
    Returns:
        list[dict]: 单个样本（单目 N=1）的 meta。
    """
    cam2img = np.asarray(cam2img, dtype=np.float64).reshape(3, 3)
    lidar2cam = np.asarray(lidar2cam, dtype=np.float64).reshape(4, 4)
    viewpad = np.eye(4, dtype=np.float64)
    viewpad[:3, :3] = cam2img
    lidar2img = viewpad @ lidar2cam  # 4x4
    h, w = int(img_size[0]), int(img_size[1])
    return [{
        'pad_shape': (h, w),
        'img_shape': [(h, w)],          # 单目、无 pad
        'cam2img': [cam2img],
        'lidar2cam': [lidar2cam],
        'lidar2img': [lidar2img],
    }]


class BEVOCCExportWrapper(nn.Module):
    """导出包装：归一化输入 (B,3,H,W) -> (各 head logits)。

    只走 backbone + FPN + 各 head。相机标定有两种处理方式：
      - 固定标定：img_metas 为 Python 常量（cam2img/lidar2cam 固化进图，
        head 内部 numpy 取逆）。
      - 动态标定（--dynamic-calib）：图像尺寸(img_shape/pad_shape)烘焙为
        常量，但 3D 位置编码用的投影逆矩阵由图输入 img2lidar(B,1,4,4) 提供
        （= inv(viewpad(cam2img) @ lidar2cam)，宿主端算好后喂入），因此
        相机内外参可在部署时随时更换，无需重新导出。
    """

    def __init__(self, model, img_metas, dynamic_calib=False,
                 img_shape=(384, 640)):
        super().__init__()
        self.model = model
        self.img_metas = img_metas  # 固定标定导出用（动态模式下不使用）
        self.dynamic_calib = dynamic_calib
        self.img_shape = (int(img_shape[0]), int(img_shape[1]))

    def _bev_img_metas(self, x, img2lidar=None):
        """BEV head 需要的 img_metas。

        动态模式：复制 B 份（head.forward 的 mask 循环按 batch 逐样本取
        meta['img_shape']，需要 B 份；每份里 'img2lidar' 是同一个
        (B, 1, 4, 4) 图内张量，位置编码分支只取 meta[0]）。
        固定模式：直接返回烘焙好的常量 img_metas。
        """
        if not self.dynamic_calib:
            return self.img_metas
        h, w = self.img_shape
        meta = {
            'pad_shape': (h, w),
            'img_shape': [(h, w)],       # 全幅内容 = 输入画布(640x384)
            'img2lidar': img2lidar,      # (B, 1, 4, 4) 图内输入
        }
        return [meta] * x.shape[0]

    def forward(self, x, img2lidar=None):
        feats = list(self.model.extract_feat(x))  # backbone + FPN
        outs = []
        # 通用多 head：先所有"图像分割"型 head（无需 img_metas），
        # 再所有 BEV OCC 型 head（需 img_metas 做 3D 位置编码）。
        # 顺序与 config.onnx_export_cfg.output_names 一一对应。
        # BEVOCC head 通过 hasattr(bev_level) 识别；其余按 seg 处理。
        for head in self.model.bbox_heads:
            if hasattr(head, 'bev_level'):
                continue  # BEV head 放后面统一处理
            outs.append(head.forward(feats)['seg_preds'])
        bev_metas = self._bev_img_metas(x, img2lidar)
        for head in self.model.bbox_heads:
            if not hasattr(head, 'bev_level'):
                continue
            outs.append(
                head.forward(feats, bev_metas)['bev_occ_preds'])
        return tuple(outs)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export BEVOCC/seg MultiHeadDetector to ONNX')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--checkpoint', default=None, help='checkpoint path')
    parser.add_argument('--output', default=None,
                        help='output .onnx path (default: alongside checkpoint)')
    parser.add_argument('--device', default='cpu',
                        help='export device (cpu recommended; avoids GPU conflict)')
    parser.add_argument('--opset', type=int, default=14,
                        help='ONNX opset version (default 14 for MultiheadAttention)')
    parser.add_argument('--dynamic', action='store_true',
                        help='enable dynamic batch axis')
    parser.add_argument('--no-validate', action='store_true',
                        help='skip onnxruntime output validation')
    parser.add_argument('--no-simplify', action='store_true',
                        help='skip onnx-simplifier (默认导出后会做 simplify 精简)')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='override config key=value，如 '
                             'model.bbox_head.1.bev_h=32 '
                             'model.bbox_head.1.bev_level=2')
    # 相机标定（部署前务必替换为真实值；默认占位 pinhole + 单位外参）
    parser.add_argument('--cam2img', nargs=9, type=float, default=None,
                        help='3x3 camera intrinsic (9 floats)')
    parser.add_argument('--lidar2cam', nargs=16, type=float, default=None,
                        help='4x4 camera extrinsic lidar->cam (16 floats)')
    # 动态标定模式：相机内外参不进图，改为运行时图输入 img2lidar(B,1,4,4)。
    # 与 --cam2img/--lidar2cam 二选一（互斥），适合"暂时没有真实标定/换相机不用重导"。
    parser.add_argument('--dynamic-calib', action='store_true',
                        help='导出动态相机标定 ONNX：新增图输入 img2lidar '
                             '(B,1,4,4) = inv(viewpad(cam2img)@lidar2cam)，'
                             '相机参数不再固化')
    return parser.parse_args()


def default_cam2img(h=384, w=640):
    """占位 pinhole 内参（约 90° 水平 FOV 前视相机）。部署前用真实标定替换。"""
    fx = fy = float(w) / 2.0
    cx, cy = float(w) / 2.0, float(h) / 2.0
    return [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]


def default_lidar2cam():
    return np.eye(4).tolist()


def img2lidar_from_cam(cam2img, lidar2cam):
    """由 cam2img(内参) + lidar2cam(外参) 计算位置编码所需的投影逆矩阵。

    img2lidar = inv(lidar2img) = inv(viewpad(cam2img) @ lidar2cam)
    语义：把图像上 (u*d, v*d, d, 1) 的射线点投回 BEV/ego(voxel) 系。
    部署端建议同样在 float64 下算好再转 float32 喂给 ONNX。

    Args:
        cam2img (np.ndarray | list): 3x3 相机内参（须缩放/对齐到模型输入尺寸）。
        lidar2cam (np.ndarray | list): 4x4 相机外参（lidar/ego -> 相机）。
    Returns:
        np.ndarray: (4, 4) float64 = inv(lidar2img)。
    """
    cam2img = np.asarray(cam2img, dtype=np.float64).reshape(3, 3)
    lidar2cam = np.asarray(lidar2cam, dtype=np.float64).reshape(4, 4)
    viewpad = np.eye(4, dtype=np.float64)
    viewpad[:3, :3] = cam2img
    lidar2img = viewpad @ lidar2cam
    return np.linalg.inv(lidar2img)


def _simplify_onnx(save_path):
    """用 onnx-simplifier 精简 ONNX（同 tools/deployment/torch2onnx.py）。"""
    try:
        from onnxsim import simplify
        import onnx
        model = onnx.load(save_path)
        model_simp, check = simplify(model)
        if check:
            onnx.save(model_simp, save_path)
            print(f'[INFO] ONNX simplified -> {save_path}')
        else:
            print('[WARN] simplification check failed, keeping original')
    except ImportError:
        print('[WARN] onnx-simplifier not installed, skip simplify')
    except Exception as e:
        print(f'[WARN] simplify error: {e}, keeping original')


def main():
    args = parse_args()
    set_multi_processing(distributed=False)

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    # 注册 projects.BEVOCC 等自定义模块（head/检测器），与 cfg.custom_imports 一致
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    if cfg.get('default_scope'):
        DefaultScope.get_instance(cfg.default_scope,
                                  scope_name=cfg.default_scope)

    # ---- 构建模型并加载权重 ----
    model = MODELS.build(cfg.model)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location=args.device)
        print(f'[INFO] loaded checkpoint: {args.checkpoint}')
    else:
        print('[WARN] no checkpoint, using randomly initialized weights')

    model.to(args.device)
    model.eval()

    # ---- 导出参数：优先取 config.onnx_export_cfg ----
    onnx_cfg = cfg.get('onnx_export_cfg', None) or {}
    if isinstance(onnx_cfg, dict):
        input_shape_cfg = onnx_cfg.get('input_shape')          # (H, W)
        input_name_cfg = onnx_cfg.get('input_name', ['input'])
        output_names_cfg = onnx_cfg.get('output_names')        # [seg_out, bev_occ_out]
    else:
        input_shape_cfg = getattr(onnx_cfg, 'input_shape', None)
        input_name_cfg = getattr(onnx_cfg, 'input_name', ['input'])
        output_names_cfg = getattr(onnx_cfg, 'output_names', None)

    input_shape = (1, 3, int(input_shape_cfg[0]), int(input_shape_cfg[1])) \
        if input_shape_cfg else (1, 3, 384, 640)
    input_names = [input_name_cfg[0]] if isinstance(input_name_cfg,
                                                    (list, tuple)) else [
                                                        input_name_cfg]
    output_names = list(output_names_cfg) if output_names_cfg else [
        'seg_out', 'bev_occ_out']
    print(f'[INFO] input_shape={input_shape} input_names={input_names} '
          f'output_names={output_names} opset={args.opset}')

    # ---- 相机标定 / 动态标定图输入 ----
    dynamic_calib = bool(args.dynamic_calib)
    img_h, img_w = int(input_shape[2]), int(input_shape[3])
    if not dynamic_calib:
        # 固定标定模式：内外参烘焙成常量（默认占位，部署前替换）
        cam2img = args.cam2img if args.cam2img is not None else default_cam2img(
            h=img_h, w=img_w)
        lidar2cam = args.lidar2cam if args.lidar2cam is not None else default_lidar2cam()
        img_metas = build_fixed_img_metas(cam2img, lidar2cam,
                                          img_size=(img_h, img_w))

        cam2img_np = np.asarray(cam2img, dtype=np.float64).reshape(3, 3)
        lidar2cam_np = np.asarray(lidar2cam, dtype=np.float64).reshape(4, 4)
        missing = []
        if args.cam2img is None:
            missing.append('cam2img(内参)')
        if args.lidar2cam is None:
            missing.append('lidar2cam(外参)')
        print('\n' + '=' * 74)
        print('[相机标定] 以下参数将作为【常量】固化进 ONNX：')
        print(f'  cam2img  (3x3 内参): fx={cam2img_np[0, 0]:.4f}  '
              f'fy={cam2img_np[1, 1]:.4f}  cx={cam2img_np[0, 2]:.4f}  '
              f'cy={cam2img_np[1, 2]:.4f}')
        for row in cam2img_np:
            print('    ' + ' '.join(f'{v:12.6f}' for v in row))
        print('  lidar2cam (4x4 外参, lidar/ego -> cam):')
        for row in lidar2cam_np:
            print('    ' + ' '.join(f'{v:14.8f}' for v in row))
        if missing:
            print('\n  [!!! 关键提醒 !!!] 未提供 ' + '、'.join(missing)
                  + '，已回退到【占位默认值】：')
            print('  [!!!] 内参 = pinhole(fx=fy=W/2, cx=W/2, cy=H/2)，'
                  '外参 = 单位阵 —— BEVOCC 的 BEV 3D 位置编码几何是错的，'
                  '只适合出图/调试，不能用于真实部署。')
            print('  [!!!] 部署前必须用真实相机标定重新导出：')
            print('      --cam2img   <fx 0 cx  0 fy cy  0 0 1>      (9 floats, 行主序)')
            print('      --lidar2cam <4x4 外参, lidar->cam 16 floats>')
        else:
            print('  [OK] 使用用户提供的相机内外参。')
        print('=' * 74 + '\n')
    else:
        # 动态标定模式：相机参数不进图；img_shape/pad_shape(=输入画布)烘焙为
        # 常量，真实 3D 几何由运行时图输入 img2lidar(B,1,4,4) 提供。
        img_metas = build_fixed_img_metas(
            default_cam2img(h=img_h, w=img_w), default_lidar2cam(),
            img_size=(img_h, img_w))  # 仅占位（wrapper 动态模式下不使用）
        print('\n' + '=' * 74)
        print('[动态相机标定] --dynamic-calib 已启用：')
        print('  相机内外参【不固化】进 ONNX；图新增输入 '
              'img2lidar (B,1,4,4, float32)：')
        print('    img2lidar = inv(lidar2img) = '
              'inv(viewpad(cam2img) @ lidar2cam)')
        print('  语义 = 图像齐次射线点 -> BEV/ego(voxel) 系的 4x4 投影逆矩阵；')
        print('  图内只有 MatMul、无 Inverse 算子（对 RKNN 友好），')
        print('  部署端每次按真机标定在 float64 下算好转 float32 喂入即可，'
              '换相机无需重新导出。')
        print('  [!!!] 导出时的占位 img2lidar 只定形状/类型，不影响语义。')
        print('  [!!!] cam2img 必须按模型输入尺寸(640x384)缩放过，'
              '与训练时 ResizeBEVOCC 缩放内参一致。')
        print('=' * 74 + '\n')

    wrapper = BEVOCCExportWrapper(
        model, img_metas, dynamic_calib=dynamic_calib,
        img_shape=(img_h, img_w)).to(args.device)
    wrapper.eval()

    # ---- 输出路径 ----
    if args.output:
        onnx_path = args.output
    elif args.checkpoint:
        ckpt_dir = os.path.dirname(args.checkpoint)
        ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        onnx_path = os.path.join(ckpt_dir, f'{ckpt_stem}.onnx')
    else:
        cfg_dir = os.path.dirname(args.config)
        onnx_path = os.path.join(cfg_dir, 'model_bevocc_untrained.onnx')
    os.makedirs(os.path.dirname(onnx_path) or '.', exist_ok=True)

    # ---- 导出 ----
    dummy = torch.randn(*input_shape, device=args.device)
    export_inputs = (dummy,)
    extra_feeds = {}   # 动态标定模式下的额外图输入（如 img2lidar）
    if dynamic_calib:
        # 占位 img2lidar = 单位阵（只定形状/类型；真实几何由部署端喂入）
        placeholder = torch.eye(4, dtype=torch.float32,
                                device=args.device).view(1, 1, 4, 4)
        export_inputs = (dummy, placeholder)
        extra_feeds['img2lidar'] = placeholder
        input_names = ['input', 'img2lidar']

    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    if args.dynamic:
        dyn_axes = {input_names[0]: {0: 'batch', 2: 'height', 3: 'width'}}
        if dynamic_calib:
            dyn_axes['img2lidar'] = {0: 'batch'}
        for out in output_names:
            dyn_axes[out] = {0: 'batch'}
        export_kwargs['dynamic_axes'] = dyn_axes

    print(f'[INFO] ONNX inputs: {input_names} outputs: {output_names}')
    with torch.no_grad():
        torch.onnx.export(wrapper, export_inputs, onnx_path, **export_kwargs)
    print(f'[OK] ONNX exported -> {onnx_path}')

    # ---- ONNX 精简（默认开，--no-simplify 关闭；与 tools/deployment/torch2onnx.py 一致）----
    if not args.no_simplify:
        _simplify_onnx(onnx_path)

    # ---- 校验（可选） ----
    if not args.no_validate and ort is not None:
        _validate(wrapper, onnx_path, dummy, input_names, output_names,
                  extra_inputs=extra_feeds)
    else:
        print('[WARN] validation skipped (onnxruntime not available '
              'or --no-validate)')


def _validate(wrapper, onnx_path, dummy, input_names, output_names,
              extra_inputs=None):
    """校验 torch 与 onnx 输出一致性。

    extra_inputs: dict {input_name: torch.Tensor}，动态标定模式的额外图输入
    （如 img2lidar）。wrapper 前向按 (dummy, *extra_tensors) 顺序传参；
    onnx session 的 feed 同样补上这些输入。
    """
    extra_inputs = extra_inputs or {}
    with torch.no_grad():
        torch_outs = wrapper(dummy, *extra_inputs.values())
        torch_flat = [t.detach().cpu().numpy() for t in torch_outs]

    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    feed = {input_names[0]: dummy.detach().cpu().numpy()}
    feed.update(
        {k: v.detach().cpu().numpy() for k, v in extra_inputs.items()})
    onnx_outs = sess.run(None, feed)

    ok_all = True
    for i, (t, o) in enumerate(zip(torch_flat, onnx_outs)):
        o = np.asarray(o)
        if t.shape != o.shape:
            print(f'[FAIL] output[{i}] {output_names[i]} shape '
                  f'torch={t.shape} onnx={o.shape}')
            ok_all = False
            continue
        max_diff = float(np.max(np.abs(t - o))) if t.size else 0.0
        # 分类 logits：用放宽阈值（onnx-simplifier 会让大图带 ~1e-4~1e-3
        # 数值扰动，不影响 argmax），并额外报告逐像素 argmax 一致性。
        ok = np.allclose(t, o, atol=1e-3, rtol=1e-3)
        argmax_eq = True
        if t.ndim >= 3:
            argmax_eq = bool(
                np.array_equal(t.argmax(axis=1), o.argmax(axis=1)))
        ok_all &= ok
        print(f'[{"OK" if ok else "FAIL"}] {output_names[i]} '
              f'shape={t.shape} max_diff={max_diff:.3e} '
              f'argmax_match={argmax_eq}')
    if not ok_all:
        raise RuntimeError('[FAIL] ONNX outputs do not match PyTorch')
    print('[OK] ONNX outputs match PyTorch')


if __name__ == '__main__':
    main()
