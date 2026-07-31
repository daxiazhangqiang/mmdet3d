# tools/deployment/torch2onnx.py — 端到端 ONNX 导出
import os
import argparse

import numpy as np
import torch

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from mmengine.config import Config
from mmdet3d.registry import MODELS
from mmengine.runner import load_checkpoint
from mmengine.model.utils import revert_sync_batchnorm
from mmengine.registry import DefaultScope


def _recursive_flatten(outputs):
    """递归展开嵌套 list/tuple 中的所有 Tensor 为一级平铺列表."""
    flat = []
    if isinstance(outputs, torch.Tensor):
        flat.append(outputs)
    elif isinstance(outputs, (list, tuple)):
        for item in outputs:
            flat.extend(_recursive_flatten(item))
    return flat


def export_e2e(model, save_path, input_shape=(1, 3, 640, 640),
               dynamic=False, output_names=None, simplify=False,
               dummy=None):
    """端到端导出多任务模型为 ONNX.

    Args:
        model: 模型实例 (MultiHeadDetector).
        save_path: 导出 .onnx 路径.
        input_shape: (B, C, H, W) 固定输入形状.
        dynamic: 是否启用动态 batch/尺寸.
        output_names: 自定义输出名 (留空则 output_0, output_1, ...).
        simplify: 是否用 onnx-simplifier 优化.
    """
    model.eval()
    if dummy is None:
        dummy = torch.randn(*input_shape)
    # 先跑一次拿到输出 tensor 总数 (递归展平嵌套结构)
    with torch.no_grad():
        sample = model(dummy)
        flat_sample = _recursive_flatten(sample)
        output_count = len(flat_sample)
    print(f'[INFO] {output_count} output tensors detected')

    if not output_names:
        output_names = [f'output_{i}' for i in range(output_count)]

    export_kwargs = dict(
        input_names=['input'],
        output_names=output_names,
        opset_version=11,
        do_constant_folding=True,
    )

    if dynamic:
        export_kwargs['dynamic_axes'] = {
            'input': {0: 'batch', 2: 'h', 3: 'w'},
        }

    torch.onnx.export(model, dummy, save_path, **export_kwargs)

    if simplify:
        _simplify_onnx(save_path)
    dyn_flag = '(dynamic)' if dynamic else '(fixed)'
    print(f'[OK] E2E ONNX {dyn_flag} -> {save_path}')


def _simplify_onnx(save_path):
    """Run onnx-simplifier."""
    try:
        from onnxsim import simplify
        import onnx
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


def _torch_to_numpy(tensor):
    return tensor.detach().cpu().numpy()


def _validate_onnx(model, onnx_path, dummy):
    """Validate ONNX outputs against PyTorch."""
    if ort is None:
        print('[WARN] onnxruntime not installed, skip validation')
        return

    with torch.no_grad():
        torch_outs = model(dummy)
        torch_flat = _recursive_flatten(torch_outs)

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    onnx_inputs = {session.get_inputs()[0].name: _torch_to_numpy(dummy)}
    onnx_outputs = session.run(None, onnx_inputs)

    if len(torch_flat) != len(onnx_outputs):
        raise RuntimeError(
            f'[FAIL] output count mismatch: torch={len(torch_flat)}, onnx={len(onnx_outputs)}')

    for i, (t_out, o_out) in enumerate(zip(torch_flat, onnx_outputs)):
        t = _torch_to_numpy(t_out)
        o = np.asarray(o_out)
        if t.shape != o.shape:
            raise RuntimeError(
                f'[FAIL] output[{i}] shape: torch={t.shape}, onnx={o.shape}')
        max_diff = float(np.max(np.abs(t - o))) if t.size else 0.0
        ok = np.allclose(t, o, atol=1e-4, rtol=1e-4)
        status = 'OK' if ok else 'FAIL'
        print(f'[{status}] output[{i}] shape={t.shape} max_diff={max_diff:.3e}')
        if not ok:
            raise RuntimeError(f'[FAIL] output[{i}] mismatch (max_diff={max_diff:.3e})')
    print('[OK] ONNX outputs match PyTorch')


def main():
    parser = argparse.ArgumentParser(description='Multi-task model E2E ONNX export')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--checkpoint', default=None, help='checkpoint file path (optional, skip for untrained model)')
    parser.add_argument('--shape', default='640,640', help='input H,W')
    parser.add_argument('--dynamic', action='store_true', help='enable dynamic axes')
    parser.add_argument('--no-simplify', action='store_true', help='skip onnx-simplifier')
    parser.add_argument('--no-validate', action='store_true', help='skip accuracy validation')
    parser.add_argument('--out-dir', default=None, help='output dir (default: checkpoint dir)')
    parser.add_argument('--device', default='cpu', help='device for inference')
    parser.add_argument('--onnx', default=None, help='existing ONNX path (skip export, validate only)')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    if hasattr(cfg, 'default_scope') and cfg.default_scope:
        DefaultScope.get_instance(cfg.default_scope, scope_name=cfg.default_scope)

    detector = MODELS.build(cfg.model)
    detector = revert_sync_batchnorm(detector)
    if args.checkpoint:
        load_checkpoint(detector, args.checkpoint, map_location=args.device)
        print(f'[INFO] Loaded checkpoint: {args.checkpoint}')
    else:
        print('[INFO] No checkpoint provided, using randomly initialized weights')
    detector.to(args.device)
    detector.eval()

    # input shape
    onnx_cfg = getattr(cfg, 'onnx_export_cfg', None)
    if onnx_cfg is not None:
        input_shape_cfg = (onnx_cfg.get('input_shape') if isinstance(onnx_cfg, dict)
                           else getattr(onnx_cfg, 'input_shape', None))
        if input_shape_cfg is not None:
            h, w = int(input_shape_cfg[0]), int(input_shape_cfg[1])
            input_shape = (1, 3, h, w)
        else:
            h, w = map(int, args.shape.split(','))
            input_shape = (1, 3, h, w)
    else:
        h, w = map(int, args.shape.split(','))
        input_shape = (1, 3, h, w)
    print(f'[INFO] input_shape: {input_shape}')

    if args.checkpoint:
        ckpt_dir = args.out_dir or os.path.dirname(args.checkpoint) or '.'
        ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
    else:
        ckpt_dir = args.out_dir or os.path.dirname(args.config) or '.'
        ckpt_stem = os.path.splitext(os.path.basename(args.config))[0]
        ckpt_stem = ckpt_stem + '_untrained'
    os.makedirs(ckpt_dir, exist_ok=True)
    onnx_path = args.onnx or os.path.join(ckpt_dir, f'{ckpt_stem}_e2e.onnx')

    dummy = torch.randn(*input_shape, device=args.device)

    if args.onnx:
        print(f'[INFO] validate existing ONNX: {args.onnx}')
    else:
        output_names = None
        if onnx_cfg is not None:
            output_names = (onnx_cfg.get('output_names') if isinstance(onnx_cfg, dict)
                            else getattr(onnx_cfg, 'output_names', None))
        export_e2e(detector, onnx_path, input_shape,
                   dynamic=args.dynamic, output_names=output_names,
                   simplify=not args.no_simplify, dummy=dummy)

    if not args.no_validate:
        detector.eval()  # reset after ONNX trace may affect internal state
        _validate_onnx(detector, onnx_path, dummy)

    print(f'[DONE] ONNX saved to: {onnx_path}')


if __name__ == '__main__':
    main()
