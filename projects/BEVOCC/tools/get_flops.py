# ------------------------------------------------------------------------
# get_flops.py —— 分析 BEVOCC/seg 多任务模型 (MultiHeadDetector) 的
#              权重参数 + 计算量 (FLOPs)，按 backbone/FPN/每个 head 拆分。
#
# 用法::
#     python projects/BEVOCC/tools/get_flops.py \
#         projects/BEVOCC/configs/bevocc_seg_sepheads_24e.py \
#         [--shape 384 640] [--device cpu]
#
# 计数口径：
#   - MACs：Conv2d/Conv1d/Linear 的乘法累加数 + 每个 MultiheadAttention 的
#     完整注意力（in_proj / QK^T / AV / out_proj）。
#   - FLOPs = 2 × MACs（约等于；不含 bias 加法、softmax/exp、BN、ReLU、
#     bilinear 上采样等无乘法累加的算子）。
#   - 输入：随机张量 (1,3,H,W)（未归一化，直接喂 extract_feat，与 ONNX
#     导出同口径）；BEVOCC head 的相机标定用占位 pinhole（常量，不影响
#     计数结构）。
# ------------------------------------------------------------------------
import argparse

import torch
import torch.nn as nn

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmdet3d.registry import MODELS

from projects.BEVOCC.tools.export_onnx_bevocc import (
    build_fixed_img_metas, default_cam2img, default_lidar2cam)


def _group(name):
    """把模块全名映射到统计分组：backbone / neck / bbox_heads.<idx>"""
    p = name.split('.')
    if p[0] == 'bbox_heads' and len(p) >= 2:
        return f'{p[0]}.{p[1]}'
    return p[0]


def main():
    ap = argparse.ArgumentParser(description='BEVOCC/seg 模型参数 + FLOPs 分析')
    ap.add_argument('config', help='config 路径')
    ap.add_argument('--shape', nargs=2, type=int, default=None,
                    help='输入 (H, W)，默认取 config.onnx_export_cfg.input_shape')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    DefaultScope.get_instance(cfg.get('default_scope', 'mmdet3d'),
                              scope_name=cfg.get('default_scope', 'mmdet3d'))
    model = MODELS.build(cfg.model).to(args.device)
    model.eval()

    # 输入尺寸：优先 config.onnx_export_cfg.input_shape=(H,W)
    if args.shape:
        H, W = args.shape
    else:
        onnx_cfg = cfg.get('onnx_export_cfg', {}) or {}
        ish = onnx_cfg.get('input_shape', (384, 640))
        H, W = int(ish[0]), int(ish[1])

    # BEVOCC head 需要的固定 img_metas（占位标定，不影响 FLOPs 结构）
    cam2img = default_cam2img(h=H, w=W)
    img_metas = build_fixed_img_metas(cam2img, default_lidar2cam(),
                                      img_size=(H, W))

    # ---------------- 收集每模块 MACs ----------------
    macs_total = {}

    for name, m in model.named_modules():
        g = _group(name)
        if g in ('backbone', 'neck') or g.startswith('bbox_heads'):
            pass  # 只统计网络主干/脖子/头里的算子
        else:
            continue
        if isinstance(m, (nn.Conv2d, nn.Conv1d)):
            def make_conv(m=m, name=name):
                def fn(_m, _in, out):
                    N = out.shape[0]
                    if isinstance(_m, nn.Conv2d):
                        C, Ho, Wo = out.shape[1], out.shape[2], out.shape[3]
                        macs = N * C * Ho * Wo * (
                            _m.weight.shape[1] * _m.weight.shape[2] *
                            _m.weight.shape[3])
                    else:
                        C, Lo = out.shape[1], out.shape[2]
                        macs = N * C * Lo * (_m.weight.shape[1] *
                                             _m.weight.shape[2])
                    macs_total[_group(name)] = macs_total.get(
                        _group(name), 0.0) + float(macs)
                return fn
            m.register_forward_hook(make_conv())
        elif isinstance(m, nn.Linear):
            def make_lin(m=m, name=name):
                def fn(_m, _in, out):
                    # input: (..., in)；每 in 一个输出，MACs=N*out*in
                    x = _in[0]
                    in_f = _m.weight.shape[1]
                    tokens = x.numel() // in_f
                    macs = tokens * _m.weight.shape[0] * in_f
                    macs_total[_group(name)] = macs_total.get(
                        _group(name), 0.0) + float(macs)
                return fn
            m.register_forward_hook(make_lin())
        elif isinstance(m, nn.MultiheadAttention):
            def make_mha(m=m, name=name):
                def pre_fn(_m, args):
                    q = args[0]
                    k = args[1]
                    # q/k: (B,L,E) batch_first 或 (L,B,E)
                    if q.dim() == 3:
                        if _m.batch_first:
                            N, Lq, E = q.shape
                            Nk, Lk, _ = k.shape
                        else:
                            Lq, N, E = q.shape
                            Lk, Nk, _ = k.shape
                    else:
                        N, Lq, E = q.shape[0], q.numel() // (q.shape[-1] *
                                                             1), q.shape[-1]
                        Lk = k.shape[-2]
                    self_flag = (k is q)
                    # 投影: self=3*Lq*E^2；cross=Lq*E^2 + 2*Lk*E^2
                    proj = (3 * Lq * E * E if self_flag
                            else (Lq + 2 * Lk) * E * E)
                    attn = 2 * Lq * Lk * E      # QK^T + AV
                    out_p = Lq * E * E          # out_proj
                    macs = N * (proj + attn + out_p)
                    macs_total[_group(name)] = macs_total.get(
                        _group(name), 0.0) + float(macs)
                return pre_fn
            m.register_forward_pre_hook(make_mha())

    # ---------------- 单次前向（backbone+FPN+所有 head）----------------
    with torch.no_grad():
        x = torch.randn(1, 3, H, W, device=args.device)
        feats = model.extract_feat(x)
        for head in model.bbox_heads:
            if hasattr(head, 'num_bev_occ_classes'):
                head.forward(feats, img_metas)
            else:
                head.forward(feats)

    # ---------------- 参数统计 ----------------
    params = {}
    for name, p in model.named_parameters():
        g = _group(name)
        params[g] = params.get(g, 0.0) + p.numel()

    # ---------------- 输出 ----------------
    groups = list(dict.fromkeys(list(params.keys()) + list(macs_total.keys())))
    header = ('component', 'params(M)', 'MACs(M)', 'FLOPs(M)')
    rows = []
    tot_p = tot_m = 0.0
    for g in groups:
        p = params.get(g, 0.0)
        mac = macs_total.get(g, 0.0)
        tot_p += p
        tot_m += mac
        rows.append((g, p / 1e6, mac / 1e6, mac * 2 / 1e6))
    rows.append(('TOTAL', tot_p / 1e6, tot_m / 1e6, tot_m * 2 / 1e6))

    w0 = max(len(h) for h in header)
    print(f'input: (1,3,{H},{W})  device={args.device}  '
          f'(FLOPs = 2 x MACs; 不含 softmax/BN/上采样)')
    print('-' * (w0 + 46))
    print(f'{"component".ljust(w0)}  {header[1]:>10} {header[2]:>10} '
          f'{header[3]:>10}')
    print('-' * (w0 + 46))
    for r in rows:
        print(f'{r[0].ljust(w0)}  {r[1]:>10.3f} {r[2]:>10.1f} '
              f'{r[3]:>10.1f}')
    print('-' * (w0 + 46))
    print('注：GFLOPs 如需可自行 /1000；结果仅供结构对比，谨慎用于论文。')


if __name__ == '__main__':
    main()
