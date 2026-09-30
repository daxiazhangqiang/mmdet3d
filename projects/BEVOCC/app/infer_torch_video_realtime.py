#!/usr/bin/env python3
# ------------------------------------------------------------------------
# infer_torch_video.py —— 统一 torch 视频/实时推理脚本
#
# 一个脚本、一套预处理/上色，输入两种来源任选：
#   * 宿主机实时流（默认，无 --video 时）：连 Windows camera_stream_server，
#     录 raw_{ts}.mp4(640x384 原画) + 6 路结果；
#   * 离线 mp4（--video raw_xxx.mp4）：只写 6 路结果（预处理与实拍一致，供离线验证/A-B）。
# 模型 = config + checkpoint 的 torch MultiHeadDetector（static/dynamic/BEV 3 头）。
#
# 预处理链（与训练/标定/ONNX 完全一致）：
#   帧(640x384 BGR, 去畸变前) -> (可选)去畸变(calib.npz) -> BGR2RGB ->
#   (RGB-mean)/std(123.675/116.28/103.53, 58.395/57.12/57.375) -> (1,3,384,640)。
#   BEV 头 3D 位置编码：onnx_input.json 的 img2lidar -> lidar2img=inv(img2lidar)
#   -> img_metas['lidar2img']（同 export_onnx 固定标定语义）。
# Head 驱动：feats=extract_feat(x)；seg head(无 bev_level)→forward(feats)['seg_preds']；
#   BEV head(有 bev_level)→forward(feats, img_metas)['bev_occ_preds']。
#
# 后处理：--post 总开关（默认关，只输出原始 argmax）。
#   打开后 clean_frag 小连通域剔除 + min-conf 低置信置灰 一起生效；
#   可调 --frag-k / --frag-min-area / --min-conf。
#
# 用法（CONFIG CHECKPOINT 为位置参数，顺序固定）:
#   实时流（默认不存；加 --save 才录 raw+6 路）:
#     python projects/BEVOCC/app/infer_torch_video.py \
#         projects/BEVOCC/configs/bevocc_seg_sepheads_b16_100e_frozen.py \
#         work_dirs/bevocc_seg_baseline/epoch_10.pth [--save]
#   离线 mp4:
#     python ... CONFIG CHECKPOINT --video bevocc_videos/raw_20260904_151309.mp4
#   对比原始/后处理: 默认关，加 --post 开全部后处理（clean_frag+min-conf）。
#   默认不保存；--save 时写 raw 原画 + 6 路结果，默认最多存
#   54000 帧（~1h@15fps），可用 --max-save-frames 调整（0=不限）。
# 三窗口实时预览（static/dynamic/BEV），q/ESC 退出。
# ------------------------------------------------------------------------
import argparse
import importlib.util
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import torch

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.utils import import_modules_from_strings
from mmengine.utils.dl_utils import set_multi_processing

from mmdet3d.registry import MODELS

APP_DIR = os.path.dirname(os.path.abspath(__file__))
INFER_ONNX = os.path.join(APP_DIR, 'infer_onnx_bevocc_realtime.py')

# 复用实时 ONNX app 的调色板/类名/叠加函数（单一数据源，保证跨脚本一致）
_spec = importlib.util.spec_from_file_location('_infer_onnx', INFER_ONNX)
_inf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inf)

STATIC_PALETTE_RGB = _inf.STATIC_PALETTE_RGB
DYNAMIC_PALETTE_RGB = _inf.DYNAMIC_PALETTE_RGB
BEV_PALETTE_RGB = _inf.BEV_PALETTE_RGB
label_to_bgr = _inf.label_to_bgr
overlay_seg = _inf.overlay_seg
draw_bev_pip = _inf.draw_bev_pip
MEAN = _inf.MEAN
STD = _inf.STD

# 低置信(unknown)灰 + 扩展调色板（static 第 11 号 = unknown 灰；默认不用）
UNKNOWN_RGB = (150, 150, 150)
STATIC_PALETTE_EXT = STATIC_PALETTE_RGB + [UNKNOWN_RGB]

# 单次录制保存帧数上限（~1h @ 15fps）；0 = 不限制
MAX_SAVE_FRAMES_DEFAULT = 54000

_running = True


def _sig(signum, frame):
    global _running
    _running = False


signal.signal(signal.SIGINT, _sig)


# ----------------------------------------------------------------------
# 取流（宿主机）
# ----------------------------------------------------------------------
def get_windows_host():
    try:
        out = subprocess.run(['ip', 'route', 'show', 'default'],
                             capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            for p in line.split():
                if p.count('.') == 3:
                    return p
    except Exception:
        pass
    return 'localhost'


def recv_exact(sock, n):
    b = b''
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c:
            raise ConnectionError('connection closed')
        b += c
    return b


def recv_frame(sock):
    hdr = recv_exact(sock, 4)
    L = struct.unpack('>I', hdr)[0]
    if L <= 0 or L > 20_000_000:
        raise ValueError(f'bad frame length {L}')
    jpeg = recv_exact(sock, L)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('JPEG decode failed')
    return img


# ----------------------------------------------------------------------
# 预处理 / 模型
# ----------------------------------------------------------------------
def build_undistort_maps(calib_npz):
    """calib.npz(K/dist, native 640x384) -> 去畸变映射 (map1,map2)。"""
    d = np.load(calib_npz)
    K = d['K']
    dist = d['dist']
    if dist.ndim == 1:
        dist = dist.reshape(1, -1)
    nw, nh = int(d['native'][0]), int(d['native'][1])
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (nw, nh),
                                         cv2.CV_32FC1)
    return m1, m2


def normalize_frame(bgr, w=640, h=384):
    """任意分辨率 BGR 帧 -> (h,w)。"""
    if bgr.shape[:2] != (h, w):
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    return bgr


def bgr_to_model_tensor(bgr, m1=None, m2=None):
    """BGR(640x384) -> (1,3,384,640) float32 torch = (RGB-mean)/std。"""
    if m1 is not None:
        bgr = cv2.remap(bgr, m1, m2, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - MEAN) / STD
    x = rgb.transpose(2, 0, 1)[None]  # (1,3,H,W)
    return torch.from_numpy(np.ascontiguousarray(x)).float()


def load_lidar2img(img2lidar_json):
    """onnx_input.json 的 img2lidar(4x4) -> lidar2img(4x4 float64)。"""
    with open(img2lidar_json) as f:
        i2l = np.asarray(json.load(f)['img2lidar'], dtype=np.float64)
    i2l = i2l.reshape(4, 4)
    return np.linalg.inv(i2l)


def clean_frag_map(lab, num_classes, k=3, min_area=12):
    """碎片后处理：逐类剔面积<min_area 的小连通域，用 k×k 多数类回填。
    255 视为 ignore：不参与计数、不会被回填成其它类。"""
    lab0 = np.asarray(lab)
    H, W = lab0.shape
    if num_classes <= 0 or lab0.size == 0:
        return lab0
    dtype = lab0.dtype
    labi = lab0.astype(np.int64)
    remove = np.zeros((H, W), bool)
    for c in range(num_classes):
        m = (labi == c).astype(np.uint8)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            continue
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
                remove |= (lbl == i)
    if not remove.any():
        return lab0
    if k % 2 == 0:
        k += 1
    r = k // 2
    cnts = np.zeros((num_classes, H, W), np.float32)
    kernel = np.ones((k, k), np.float32)
    for c in range(num_classes):
        mm = (labi == c).astype(np.float32)
        mp = cv2.copyMakeBorder(mm, r, r, r, r, cv2.BORDER_REFLECT)
        cnts[c] = cv2.filter2D(mp, -1, kernel,
                               borderType=cv2.BORDER_REFLECT)[r:r + H, r:r + W]
    maj = cnts.argmax(0).astype(dtype)
    keep = cnts.sum(0) <= 0
    maj[keep] = lab0[keep]
    out = lab0.copy()
    out[remove] = maj[remove]
    return out


def build_model(cfg, checkpoint, device):
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet3d')
    if cfg.model.get('backbone', {}).get('init_cfg'):
        cfg.model.backbone.init_cfg = None   # 权重由 checkpoint 提供，避免联网下载
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location=device, strict=True)
    model.eval()
    model.to(device)
    return model


def make_writers(out_dir, ts, fps):
    """--save 时写 raw 原画 + 6 路结果（两种模式一致，便于离线回放/A-B）。"""
    os.makedirs(out_dir, exist_ok=True)
    specs = [('raw', (640, 384)), ('static_overlay', (640, 384)),
             ('static_seg', (640, 384)), ('dynamic_overlay', (640, 384)),
             ('dynamic_seg', (640, 384)), ('bevocc_overlay', (640, 384)),
             ('bevocc', (384, 384))]
    wrs = {}
    for prefix, size in specs:
        p = os.path.join(out_dir, f'{prefix}_{ts}.mp4')
        w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        wrs[prefix] = w
        print(f'[INFO] will write {p}')
    return wrs


def _draw_labels(static_over, dyn_over, bev_big):
    cv2.putText(static_over, 'STATIC seg (torch)', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(dyn_over, 'DYNAMIC seg (torch)', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(bev_big, 'BEV OCC (torch)', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def show_windows(wins, static_over, dyn_over, bev_big):
    if not wins:
        return 0
    _draw_labels(static_over, dyn_over, bev_big)
    cv2.imshow(wins['static'], static_over)
    cv2.imshow(wins['dynamic'], dyn_over)
    cv2.imshow(wins['bev'], bev_big)
    return cv2.waitKey(1) & 0xFF


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='torch 模型 视频/实时推理（stream 或 离线 mp4）')
    ap.add_argument('config', metavar='CONFIG',
                    help='模型 config .py 路径（位置参数 1，必填）')
    ap.add_argument('checkpoint', metavar='CHECKPOINT',
                    help='模型 checkpoint .pth 路径（位置参数 2，必填）')
    ap.add_argument('--video', default=None,
                    help='离线 mp4（raw_*.mp4）；不传则连宿主机实时流')
    ap.add_argument('--host', default=None, help='宿主机 IP（实时流模式）')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--calib', default='tools/post_process_for_onnx/calib.npz')
    ap.add_argument('--img2lidar',
                    default='tools/post_process_for_onnx/onnx_input.json')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out-dir', default='bevocc_videos')
    ap.add_argument('--out-fps', type=float, default=15.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save', action='store_true',
                    help='保存视频（默认不存）；写 raw 原画 + 6 路结果')
    ap.add_argument('--max-save-frames', type=int,
                    default=MAX_SAVE_FRAMES_DEFAULT,
                    help=f'单次最多保存帧数，默认 {MAX_SAVE_FRAMES_DEFAULT}'
                         '（~1h@15fps），0=不限制')
    ap.add_argument('--no-display', action='store_true')
    ap.add_argument('--no-undistort', action='store_true')
    ap.add_argument('--bev-pip-size', type=int, default=224)
    # 后处理总开关（默认关）——clean_frag + min-conf 一起生效
    ap.add_argument('--post', action='store_true',
                    help='开启全部模型输出后处理（默认关）：'
                         'clean_frag 小连通域剔除 + min-conf 低置信置灰')
    ap.add_argument('--frag-k', type=int, default=5,
                    help='clean_frag 邻域核大小（--post 时生效）')
    ap.add_argument('--frag-min-area', type=int, default=24,
                    help='clean_frag 最小连通域面积（--post 时生效）')
    ap.add_argument('--min-conf', type=float, default=0.5,
                    help='static 头 softmax 最大概率<此值→unknown 灰'
                         '（--post 时生效，默认 0.5）')
    args = ap.parse_args()
    mode = 'video' if args.video else 'stream'

    if not os.path.exists(args.config):
        sys.exit(f'[ERROR] config not found: {args.config}')
    if not os.path.exists(args.checkpoint):
        sys.exit(f'[ERROR] checkpoint not found: {args.checkpoint}\n'
                 f'  本地现有: work_dirs/bevocc_seg_baseline/epoch_10.pth')
    if args.video and not os.path.exists(args.video):
        sys.exit(f'[ERROR] video not found: {args.video}')
    if not os.path.exists(args.img2lidar):
        sys.exit(f'[ERROR] img2lidar not found: {args.img2lidar}')

    set_multi_processing(distributed=False)
    cfg = Config.fromfile(args.config)
    print(f'[INFO] mode={mode}  loading torch model: {args.checkpoint}')
    model = build_model(cfg, args.checkpoint, args.device)

    seg_heads = [h for h in model.bbox_heads if not hasattr(h, 'bev_level')]
    bev_heads = [h for h in model.bbox_heads if hasattr(h, 'bev_level')]
    has_dynamic = len(seg_heads) >= 2
    print(f'[INFO] seg heads {len(seg_heads)}, bev heads {len(bev_heads)}')

    lidar2img = load_lidar2img(args.img2lidar)
    m1 = m2 = None
    if not args.no_undistort and os.path.exists(args.calib):
        m1, m2 = build_undistort_maps(args.calib)
        print('[INFO] undistort maps ready')
    else:
        print('[WARN] undistort disabled')
    img_metas = [{'pad_shape': (384, 640), 'img_shape': [(384, 640)],
                  'lidar2img': [lidar2img]}]

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    wrs = {} if not args.save else make_writers(args.out_dir, ts, args.out_fps)

    wins = {}
    if not args.no_display:
        titles = ['TORCH static overlay (q/ESC quit)', 'TORCH dynamic overlay',
                  'TORCH BEV occ']
        x = 0
        for t in titles:
            cv2.namedWindow(t, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(t, 480, 360)
            cv2.moveWindow(t, x, 40)
            x += 500
        wins = {'static': titles[0], 'dynamic': titles[1], 'bev': titles[2]}

    # ---- 输入源 ----
    if mode == 'stream':
        host = args.host or get_windows_host()
        print(f'[INFO] connecting {host}:{args.port} ...')
        sock = socket.create_connection((host, args.port), timeout=10)
        nframes = -1
    else:
        sock = None
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f'[ERROR] cannot open video: {args.video}')
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f'[INFO] replay: {args.video} ({nframes} frames)')

    n = 0
    n_saved = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        while _running and (args.limit == 0 or n < args.limit):
            # ---- 取一帧 ----
            if mode == 'stream':
                try:
                    bgr = recv_frame(sock)
                except Exception as e:
                    print('[INFO] stream ended/lost:', e)
                    break
            else:
                ok, bgr = cap.read()
                if not ok:
                    print('[INFO] video ended')
                    break
            bgr = normalize_frame(bgr)
            can_write = bool(wrs) and (args.max_save_frames <= 0 or
                                       n_saved < args.max_save_frames)
            if can_write and 'raw' in wrs:
                wrs['raw'].write(bgr)

            # ---- torch 前向 ----
            x = bgr_to_model_tensor(bgr, m1, m2).to(args.device)
            feats = list(model.extract_feat(x))
            segs, bev = [], None
            for h in model.bbox_heads:
                if hasattr(h, 'bev_level'):
                    bev = h.forward(feats, img_metas)['bev_occ_preds']
                else:
                    segs.append(h.forward(feats)['seg_preds'])
            sa = segs[0][0].argmax(0).detach().cpu().numpy().astype(np.uint8)
            if args.post:   # 后处理总开关：min-conf 门控 + clean_frag
                p = torch.softmax(segs[0][0], dim=0)
                conf, am = p.max(0)
                sa = np.where(conf.detach().cpu().numpy() >= args.min_conf,
                              am.detach().cpu().numpy(), 255).astype(np.uint8)
                sa = clean_frag_map(sa, num_classes=11, k=args.frag_k,
                                    min_area=args.frag_min_area)
            vis = sa.copy()
            vis[vis == 255] = 11
            s_col = cv2.resize(label_to_bgr(vis, STATIC_PALETTE_EXT), (640, 384),
                               interpolation=cv2.INTER_NEAREST)
            s_big = cv2.resize(vis, (640, 384), interpolation=cv2.INTER_NEAREST)
            s_over = overlay_seg(bgr, s_big, STATIC_PALETTE_EXT)

            if has_dynamic:
                da = segs[1][0].argmax(0).detach().cpu().numpy().astype(np.uint8)
                if args.post:   # dynamic 头同样走 clean_frag
                    da = clean_frag_map(da, num_classes=4, k=args.frag_k,
                                        min_area=args.frag_min_area)
                d_col = cv2.resize(label_to_bgr(da, DYNAMIC_PALETTE_RGB),
                                   (640, 384), interpolation=cv2.INTER_NEAREST)
                d_big = cv2.resize(da, (640, 384),
                                   interpolation=cv2.INTER_NEAREST)
                d_over = overlay_seg(bgr, d_big, DYNAMIC_PALETTE_RGB,
                                     skip_class=0)
            else:
                d_over = bgr.copy()

            ba = bev[0].argmax(0).detach().cpu().numpy().astype(np.uint8)
            b_col = label_to_bgr(ba, BEV_PALETTE_RGB)
            b_big = cv2.resize(b_col, (384, 384), interpolation=cv2.INTER_NEAREST)
            b_over = draw_bev_pip(bgr, b_col, size=args.bev_pip_size)

            # ---- 写视频（默认不存；--save 才写，达帧数上限自动停录） ----
            if can_write:
                wrs['static_overlay'].write(s_over)
                wrs['static_seg'].write(s_col)
                if has_dynamic:
                    wrs['dynamic_overlay'].write(d_over)
                    wrs['dynamic_seg'].write(d_col)
                wrs['bevocc_overlay'].write(b_over)
                wrs['bevocc'].write(b_big)
                n_saved += 1
                if (args.max_save_frames > 0 and
                        n_saved >= args.max_save_frames):
                    for _w in wrs.values():
                        _w.release()
                    print(f'[INFO] 到达保存上限 {n_saved} 帧，停止录视频'
                          '（推理/预览继续）')
                    wrs = {}
            n += 1

            key = show_windows(wins, s_over, d_over, b_big)
            if key in (ord('q'), 27):
                break
            if n % 50 == 0:
                print(f'[INFO] {n} frames')

    if mode == 'stream' and sock is not None:
        sock.close()
    if mode == 'video':
        cap.release()
    if wins:
        cv2.destroyAllWindows()
    for w in wrs.values():
        w.release()
    el = time.perf_counter() - t0
    print(f'[INFO] done. frames={n} saved={n_saved} in {el:.1f}s '
          f'({n / el:.1f} fps)'
          f' -> {args.out_dir if args.save else "(save disabled)"}')


if __name__ == '__main__':
    main()
