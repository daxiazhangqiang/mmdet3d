#!/usr/bin/env python
# -------------------------------------------------------------------------
# tools/model_converters/torch2onnx_pter.py
#
# 将 PETR 系列 3D 多视角模型导出为 ONNX。
#
# 用法示例（旧版 megvii PETR，BEVSeg/车道线检测，需 mmcv 1.x + mmdet 2.x + mmdet3d 0.x）:
#   python tools/model_converters/torch2onnx_pter.py \
#       projects/configs/petrv2/petrv2_BEVseg.py \
#       --checkpoint ckpts/xxx.pth --shape 640,1600 --cams 6 --device cuda
#
# 用法示例（新版 mmdet3d 1.x + mmengine，本机 openmmlab 环境）:
#   python tools/model_converters/torch2onnx_pter.py \
#       mmdetection3d/projects/PETR/configs/petr_vovnet_gridmask_p4_800x320.py \
#       --checkpoint mmdetection3d/zhangqiang/petr_vovnet_gridmask_p4_800x320-e2191752.pth \
#       --shape 480,480 --cams 6 --device cuda
#
# 脚本自动适配两套框架：
#   - 新版：mmengine + mmdet3d 1.x（MODELS.build / model._forward）
#   - 旧版：mmcv 1.x + mmdet3d 0.x（build_model / extract_feat + pts_bbox_head）
#
# 输出头支持检测（all_cls_scores / all_bbox_preds）与分割（all_lane_preds）
# 等任意张量输出，导出时自动按原字典 key 展平为多个 ONNX 输出。
#
# 相机参数（--cam-params JSON）格式:
#   {"cam2img": [[4x4], ...], "lidar2cam": [[4x4], ...]}
# 未提供时使用单位相机参数，仅用于结构/形状验证，不用于真实推理。
# -------------------------------------------------------------------------
import os
import sys
import json
import argparse
import importlib

import numpy as np
import torch
import torch.nn as nn

# 让 mmdetection3d 仓库根目录（含 projects/ 可被 import）。
# 本脚本位于 projects/PETR/tools/ 下，需向上 4 级才到仓库根。
ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------- 框架检测 ----------------
# 新版 mmdet3d 1.x 依赖 mmengine；旧版依赖 mmcv.runner。二者选一。
try:
    from mmengine.config import Config
    from mmengine.runner import load_checkpoint as _load_checkpoint
    from mmdet3d.registry import MODELS as MODELS_REGISTRY
    MODERN = True
except ImportError:
    MODERN = False

try:
    from mmengine.model.utils import revert_sync_batchnorm
except ImportError:
    try:
        from mmcv.runner import revert_sync_batchnorm
    except ImportError:
        revert_sync_batchnorm = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


# ---------------- 相机参数 ----------------
def default_cams(N):
    """默认相机参数：仅用于结构/形状验证，不用于真实推理。"""
    K = np.eye(4, dtype=np.float64)
    K[0, 0], K[1, 1] = 1000.0, 1000.0
    K[0, 2], K[1, 2] = 400.0, 160.0
    return [K.copy() for _ in range(N)], [np.eye(4) for _ in range(N)]


def load_cams(cam_params_path, N):
    """从 JSON 读取相机参数:
    {"cam2img": [[4x4], ...], "lidar2cam": [[4x4], ...]}
    """
    with open(cam_params_path) as f:
        data = json.load(f)
    cam2img = [np.asarray(m, dtype=np.float64) for m in data['cam2img']]
    lidar2cam = [np.asarray(m, dtype=np.float64) for m in data['lidar2cam']]
    assert len(cam2img) == len(lidar2cam) == N, \
        f'camera count mismatch: {len(cam2img)} vs {N}'
    return cam2img, lidar2cam


def build_img_metas(B, N, H, W, cam2img, lidar2cam,
                    style='modern', with_time=False, num_timestamps=None):
    """构造与数据管线一致的 img_metas（导出时固化为 ONNX 常量）。

    直接预计算 lidar2img = cam2img @ lidar2cam（与 add_lidar2img 一致），
    避免在 tracing 中执行 add_lidar2img 里的列表操作。
    两套框架共用的字段：
      - lidar2img:  list[N] of 4x4   （PETRHead.position_embeding 使用）
      - img_shape:  list[N]          （新版为 2 元组，旧版为 3 元组）
      - pad_shape:  新版 (H, W)；旧版 list[N] of 3 元组
    旧版 with_time 时还需 timestamp（每样本 2*N 个，供 view(B,-1,6)）。
    """
    lidar2img = [
        np.asarray(c, dtype=np.float64) @ np.asarray(e, dtype=np.float64)
        for c, e in zip(cam2img, lidar2cam)
    ]
    metas = []
    for _ in range(B):
        if style == 'modern':
            meta = dict(
                lidar2img=[np.array(m, dtype=np.float64) for m in lidar2img],
                img_shape=[(H, W)] * N,
                pad_shape=(H, W),
            )
        else:
            meta = dict(
                lidar2img=[np.array(m, dtype=np.float64) for m in lidar2img],
                img_shape=[(H, W, 3)] * N,
                pad_shape=[(H, W, 3)] * N,
            )
        if with_time:
            nt = num_timestamps or 2 * N  # 每样本 2 帧(当前+1 sweep) * N 相机
            meta['timestamp'] = np.arange(nt, dtype=np.float64)
        metas.append(meta)
    return metas


# ---------------- 插件注册 ----------------
def import_plugin(cfg, config_path):
    """注册 config 里引用的自定义模块（兼容新旧两种写法）。"""
    if cfg.get('custom_imports', None):
        for mod in cfg['custom_imports']['imports']:
            importlib.import_module(mod)
            print(f'[INFO] imported: {mod}')
    if cfg.get('plugin', False) and cfg.get('plugin_dir'):
        # 旧版 plugin_dir 写法：'projects/mmdet3d_plugin/' -> projects.mmdet3d_plugin
        plugin_dir = cfg.plugin_dir
        _module_dir = [m for m in os.path.dirname(plugin_dir).split('/') if m]
        _module_path = '.'.join(_module_dir)
        importlib.import_module(_module_path)
        print(f'[INFO] imported plugin: {_module_path}')


# ---------------- 输入尺寸推断 ----------------
def infer_shape_from_cfg(cfg):
    """从 config 训练管线推断输入尺寸（返回 "H,W" 字符串，找不到返回 None）。

    规则：
      - 优先看 train_pipeline / test_pipeline / val_pipeline 里的
        ResizeMultiViewImage / PadMultiViewImage，其 size 参数约定为 (W, H)
        （如 (640, 384) 表示宽 640、高 384），而 --shape 是 "H,W"，
        因此这里返回 f'{h},{w}'。
      - 若管线里没有显式 resize/pad 尺寸，返回 None，由调用方回退到默认值。
    """
    for key in ('train_pipeline', 'test_pipeline', 'val_pipeline'):
        pipeline = cfg.get(key, None)
        if not pipeline:
            continue
        for p in pipeline:
            if not isinstance(p, dict):
                continue
            if p.get('type') in ('ResizeMultiViewImage', 'PadMultiViewImage'):
                size = p.get('size')
                if size:
                    w, h = int(size[0]), int(size[1])
                    return f'{h},{w}'
    return None


# ---------------- 导出包装器 ----------------
class PETRExporter(nn.Module):
    """把 img_metas 固化为常量，只暴露 imgs 一个张量输入。

    特征提取在 wrapper 内手动完成（等价于模型的 extract_feat），原因：
      - PETR.extract_img_feat 对输入做原地 squeeze_()，tracing 时会把
        batch/num_cams 尺寸搞混（B=1、N>1 时）；这里用静态 B/N/H/W reshape。
      - 新版 PETR._forward 里的 add_lidar2img 含列表操作，同样不利于 tracing，
        因此 lidar2img 在 build_img_metas 中直接预计算。
    grid_mask 在 eval 模式下是恒等变换，不影响导出结果。

    - out_names 为 None 时返回 dict，便于探测输出 key；
      设定后返回与 out_names 对应的 tuple（供 torch.onnx.export 使用）。
    - 可选把 mean/std 归一化也包进图（--raw-input 时启用，
      此时 ONNX 输入为 0~255 的原始 BGR 图，否则为已归一化的图）。
    """

    def __init__(self, model, img_metas, B, N, H, W,
                 mean=None, std=None, out_names=None):
        super().__init__()
        self.model = model
        self.img_metas = img_metas
        self.B, self.N, self.H, self.W = B, N, H, W
        self.out_names = out_names
        self.norm = (mean is not None and std is not None)
        if self.norm:
            self.register_buffer('mean',
                                 torch.tensor(mean, dtype=torch.float32))
            self.register_buffer('std', torch.tensor(std, dtype=torch.float32))

    def _extract_img_feat(self, imgs):
        """手动复刻 extract_img_feat：backbone -> neck -> (B, N, C, H, W)。"""
        img = imgs.reshape(self.B * self.N, 3, self.H, self.W)
        if getattr(self.model, 'use_grid_mask', False):
            img = self.model.grid_mask(img)  # eval 下恒等
        img_feats = self.model.img_backbone(img)
        if isinstance(img_feats, dict):
            img_feats = list(img_feats.values())
        if getattr(self.model, 'with_img_neck', False):
            img_feats = self.model.img_neck(img_feats)
        mlvl_feats = []
        for f in img_feats:
            mlvl_feats.append(
                f.reshape(self.B, self.N, f.shape[-3], f.shape[-2],
                          f.shape[-1]))
        return mlvl_feats

    def forward(self, imgs):
        if self.norm:
            m = self.mean.view(1, 1, -1, 1, 1)
            s = self.std.view(1, 1, -1, 1, 1)
            imgs = (imgs - m) / s
        mlvl_feats = self._extract_img_feat(imgs)
        outs = self.model.pts_bbox_head(mlvl_feats, self.img_metas)
        if self.out_names is None:
            return outs
        return tuple(outs[name] for name in self.out_names)


# ---------------- 工具 ----------------
def probe_output_names(wrapper, dummy):
    """跑一次模型，返回输出 dict 中张量的 key（保持 dict 顺序）。"""
    with torch.no_grad():
        outs = wrapper(dummy)
    assert isinstance(outs, dict), 'model output must be a dict'
    names = [k for k, v in outs.items() if isinstance(v, torch.Tensor)]
    print(f'[INFO] ONNX outputs: {names}')
    for name in names:
        print(f'       - {name}: {tuple(outs[name].shape)}')
    return names


def _simplify_onnx(save_path):
    try:
        import onnx
        from onnxsim import simplify
        model = onnx.load(save_path)
        model_simp, check = simplify(model)
        if check:
            onnx.save(model_simp, save_path)
            print(f'[INFO] ONNX simplified: {save_path}')
        else:
            print('[WARN] simplification check failed, keeping original')
    except ImportError:
        print('[WARN] onnx-simplifier not installed, skip')
    except Exception as e:
        print(f'[WARN] simplification error: {e}, keeping original')


def _validate_onnx(wrapper, onnx_path, B, N, H, W, device='cpu'):
    """对比 PyTorch 与 ONNX 输出。

    注意：PETR 内部会对输入做原地 squeeze_()，会污染传入的张量，
    所以这里用全新的 dummy，避免复用导出时被改形的张量。
    """
    if ort is None:
        print('[WARN] onnxruntime not installed, skip validation')
        return
    dummy = torch.rand(B, N, 3, H, W, device=device)
    input_np = dummy.detach().cpu().numpy()  # 先快照，避免被 squeeze_() 污染
    with torch.no_grad():
        torch_outs = wrapper(dummy)
        if isinstance(torch_outs, dict):
            torch_outs = [v for v in torch_outs.values()
                          if isinstance(v, torch.Tensor)]
    session = ort.InferenceSession(
        onnx_path, providers=['CPUExecutionProvider'])
    inp_name = session.get_inputs()[0].name
    onnx_outs = session.run(None, {inp_name: input_np})

    if len(torch_outs) != len(onnx_outs):
        raise RuntimeError(
            f'output count mismatch: torch={len(torch_outs)}, '
            f'onnx={len(onnx_outs)}')
    for i, (t, o) in enumerate(zip(torch_outs, onnx_outs)):
        t, o = t.detach().cpu().numpy(), np.asarray(o)
        if t.shape != o.shape:
            raise RuntimeError(
                f'output[{i}] shape: torch={t.shape}, onnx={o.shape}')
        diff = float(np.abs(t - o).max()) if t.size else 0.0
        ok = np.allclose(t, o, atol=1e-3, rtol=1e-3)
        print(f'[{"OK" if ok else "FAIL"}] output[{i}] shape={t.shape} '
              f'max_diff={diff:.3e}')
        if not ok:
            raise RuntimeError(f'output[{i}] mismatch (max_diff={diff:.3e})')
    print('[OK] ONNX outputs match PyTorch')


def main():
    parser = argparse.ArgumentParser(
        description='PETR (3D 多视角) 模型 ONNX 导出')
    parser.add_argument('config', nargs='?', default=None,
                        help='config file path（--simplify-only 时不需要）')
    parser.add_argument('--checkpoint', default=None, help='checkpoint path')
    parser.add_argument('--shape', default=None,
                        help='input H,W (建议为 32 的倍数)。默认 None：'
                             '优先级 用户输入 > config 训练形状 > 640x384')
    parser.add_argument('--cams', type=int, default=1, help='相机数量 N')
    parser.add_argument('--batch', type=int, default=1, help='batch size')
    parser.add_argument('--cam-params', default=None,
                        help='JSON: {"cam2img": [4x4...], "lidar2cam": [4x4...]}')
    parser.add_argument('--raw-input', action='store_true',
                        help='把 mean/std 归一化也包进图，输入为 0~255 原始图')
    parser.add_argument('--opset', type=int, default=11,
                        help='ONNX opset (transformer 相关算子可能需更高版本)')
    parser.add_argument('--no-simplify', action='store_true')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--onnx', default=None, help='已存在的 ONNX，仅验证')
    parser.add_argument('--simplify-only', action='store_true',
                        help='仅对 --onnx 指定的 ONNX 做 onnxsim 简化后退出'
                             '（不加载模型/配置，避免导出+简化叠加导致内存不足）')
    args = parser.parse_args()

    # 设备自动选择；旧版 PETR 的 reference_points 是 .cuda()，必须用 GPU
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 关闭 TF32：PyTorch 2.x 默认在 GPU 上用 TF32 卷积/矩阵乘（~1e-3 相对误差），
    # 而 ONNX (CPU fp32) 是完整 fp32。关闭后 torch 与 onnx 才能对齐校验。
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f'[INFO] framework: {"mmengine(mmdet3d 1.x)" if MODERN else "mmcv(mmdet3d 0.x)"}')
    print(f'[INFO] device: {args.device}')

    # ---- 仅简化模式：不需要 config / 模型，直接对已有 ONNX 跑 onnxsim ----
    if args.simplify_only:
        assert args.onnx, '--simplify-only 需要提供 --onnx <文件路径>'
        assert os.path.exists(args.onnx), f'文件不存在: {args.onnx}'
        _simplify_onnx(args.onnx)
        print(f'[DONE] simplified ONNX: {args.onnx}')
        return

    assert args.config, '导出/校验需要提供 config 文件路径'
    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)

    if cfg.get('default_scope'):
        try:
            from mmengine.registry import DefaultScope
            DefaultScope.get_instance(
                cfg.default_scope, scope_name=cfg.default_scope)
        except ImportError:
            pass

    # ---------------- 构建模型 ----------------
    if MODERN:
        model = MODELS_REGISTRY.build(cfg.model)
    else:
        from mmdet3d.models import build_model
        model = build_model(cfg.model)

    if revert_sync_batchnorm is not None:
        model = revert_sync_batchnorm(model)
    if args.checkpoint:
        _load_checkpoint(model, args.checkpoint, map_location=args.device)
        print(f'[INFO] Loaded checkpoint: {args.checkpoint}')
    else:
        print('[INFO] No checkpoint, using random weights')
    model.to(args.device)
    model.eval()

    # 导出用经典注意力路径（标准 MatMul/Softmax 算子），关闭 SDPA 融合核：
    # 1) 兼容 opset<=13；2) 避免 scaled_dot_product_attention 算子（RKNN 等后端不支持）
    for m in model.modules():
        if hasattr(m, 'use_sdpa'):
            m.use_sdpa = False

    # 输入尺寸优先级：用户 --shape > config 训练形状 > 默认 640x384
    if args.shape is None:
        inferred = infer_shape_from_cfg(cfg)
        args.shape = inferred or '640,384'
        print(f'[INFO] shape 未指定，使用: {args.shape}'
              f'（{"从 config 推断" if inferred else "默认 640x384"}）')
    H, W = map(int, args.shape.split(','))
    assert H % 32 == 0 and W % 32 == 0, 'H/W 应为 32 的倍数 (pad_size_divisor)'
    B, N = args.batch, args.cams

    # 相机参数（导出时固化为常量）
    if args.cam_params:
        cam2img, lidar2cam = load_cams(args.cam_params, N)
    else:
        cam2img, lidar2cam = default_cams(N)
        print('[WARN] 未提供 --cam-params，使用单位相机参数（仅结构验证）')

    # 旧版 seg head 需要 with_time 时间戳
    head_cfg = cfg.model.get('pts_bbox_head', {}) or {}
    with_time = bool(head_cfg.get('with_time', False))
    style = 'modern' if MODERN else 'old'
    img_metas = build_img_metas(B, N, H, W, cam2img, lidar2cam,
                                style=style, with_time=with_time)

    # 可选：把归一化包进图
    mean = std = None
    if args.raw_input:
        pre = cfg.model.get('data_preprocessor', {}) or {}
        mean = pre.get('mean')
        std = pre.get('std')
        if (mean is None or std is None) and not MODERN:
            norm_cfg = cfg.get('img_norm_cfg', {})
            mean, std = norm_cfg.get('mean'), norm_cfg.get('std')
        assert mean and std, 'config 缺少 data_preprocessor.mean/std 或 img_norm_cfg'
        print(f'[INFO] 归一化将包进图: mean={mean}, std={std}')

    wrapper = PETRExporter(model, img_metas, B, N, H, W,
                           mean=mean, std=std).to(args.device)
    wrapper.eval()

    # 输出路径
    if args.checkpoint:
        ckpt_dir = args.out_dir or os.path.dirname(args.checkpoint) or '.'
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
    else:
        ckpt_dir = args.out_dir or os.path.dirname(args.config) or '.'
        stem = os.path.splitext(os.path.basename(args.config))[0] + '_untrained'
    os.makedirs(ckpt_dir, exist_ok=True)
    onnx_path = args.onnx or os.path.join(ckpt_dir, f'{stem}_petr.onnx')

    dummy = torch.rand(B, N, 3, H, W, device=args.device)
    out_names = probe_output_names(wrapper, dummy)
    wrapper.out_names = out_names

    if args.onnx:
        print(f'[INFO] validate existing ONNX: {args.onnx}')
    else:
        print(f'[INFO] exporting... imgs=(B={B}, N={N}, 3, {H}, {W})')
        torch.onnx.export(
            wrapper,
            dummy,
            onnx_path,
            input_names=['imgs'],
            output_names=out_names,
            opset_version=args.opset,
            do_constant_folding=True,
        )
        print(f'[OK] saved: {onnx_path}')
        if not args.no_simplify:
            _simplify_onnx(onnx_path)

    if not args.no_validate:
        wrapper.eval()
        _validate_onnx(wrapper, onnx_path, B, N, H, W, args.device)

    print(f'[DONE] ONNX: {onnx_path}')


if __name__ == '__main__':
    main()
