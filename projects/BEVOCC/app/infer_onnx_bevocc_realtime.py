#!/usr/bin/env python3
# ------------------------------------------------------------------------
# infer_onnx_bevocc_realtime.py — BEVOCC/seg 视频流实时推理 + 可视化
#
# 输入（Windows 宿主 camera_stream_server.py，默认 640x384 模式）：
#   - input    (1,3,384,640) float32 = (RGB - mean)/std（bgr->rgb 已做）
#   - img2lidar(1,1,4,4)     float32（来自 onnx_input.json，外参标定产物）
# ONNX 三路输出: static_seg_out(1,11,96,160) / dynamic_seg_out(1,4,96,160) /
#               bev_occ_out(1,11,64,64)
#
# 预处理链（与训练/标定一致）：
#   收 640x384 BGR 帧 -> 去畸变(calib.npz K/dist 预计算映射) -> BGR2RGB ->
#   (RGB-mean)/std -> ONNX。img2lidar 每进程取一次。
#
# 输出（写入 --out-dir，统一时间戳；实时流模式额外保存 raw 原视频）：
#   raw_{ts}.mp4   实时流模式：原始相机帧 640x384（去畸变前），供离线回放
#   static_overlay_{ts}.mp4 / static_seg_{ts}.mp4
#   dynamic_overlay_{ts}.mp4 / dynamic_seg_{ts}.mp4
#   bevocc_overlay_{ts}.mp4  / bevocc_{ts}.mp4
# 执行期间同步打开 static_overlay / dynamic_overlay / bevocc 三个实时预览窗口
# （WSLg -> Windows，ASCII 文字），q/ESC 退出。
#
# 用法：
#   实时流（自动多保存 raw_{ts}.mp4 原始相机帧）:
#     python projects/BEVOCC/app/infer_onnx_bevocc_realtime.py \
#         --onnx work_dirs/bevocc_seg_baseline/epoch_10_dyncalib.onnx \
#         --calib tools/post_process_for_onnx/calib.npz \
#         --img2lidar tools/post_process_for_onnx/onnx_input.json \
#         --out-dir ./bevocc_videos
#   离线回放对比不同版本模型（无需现场；预处理与实拍一致，换 --onnx 即可）:
#     python ... --video bevocc_videos/raw_20260903_123456.mp4 \
#         --onnx <另一版本.onnx> --out-dir ./bevocc_videos_v2
#     注：录制/回放请用相同的 --no-undistort 设置，保证像素级一致。
#   单图调试（不连流）:
#     python ... --image some_640x384.jpg --no-display --limit 1
# ------------------------------------------------------------------------
import argparse
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime
from collections import deque

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

_running = True

# ---- 类别名 / RGB 调色板（与训练可视化一致）----
STATIC_NAMES = ('floor', 'wall', 'door', 'window', 'hanging', 'table',
                'chair', 'sofa', 'bed', 'cabinet', 'others')
STATIC_PALETTE_RGB = [
    (0, 160, 0), (180, 255, 0), (139, 90, 43), (0, 170, 220),
    (200, 160, 230), (255, 128, 0), (220, 60, 60), (200, 0, 160),
    (120, 60, 200), (30, 70, 200), (205, 205, 205)]

DYNAMIC_NAMES = ('background', 'person', 'cat', 'dog')
DYNAMIC_PALETTE_RGB = [
    (0, 0, 0),        # 0 background (纯色视频里为黑)
    (235, 220, 0),    # 1 person
    (0, 220, 150),    # 2 cat
    (222, 184, 135),  # 3 dog
]

BEV_NAMES = ('floor', 'wall', 'window', 'chair', 'bed', 'sofa', 'table',
             'tvs', 'furn', 'objs', 'unknown')
BEV_PALETTE_RGB = [
    (0, 160, 0), (180, 255, 0), (0, 170, 220), (220, 60, 60),
    (120, 60, 200), (200, 0, 160), (255, 128, 0), (30, 70, 200),
    (139, 90, 43), (205, 205, 205), (150, 150, 150)]

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def _signal_handler(signum, frame):
    global _running
    _running = False
    print('[INFO] shutting down ...')


signal.signal(signal.SIGINT, _signal_handler)


# ----------------------------------------------------------------------
# 网络/取流（与 camera_calib 阶段1 一致）
# ----------------------------------------------------------------------
def get_windows_host():
    try:
        out = subprocess.run(["ip", "route", "show", "default"],
                             capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            for p in line.split():
                if p.count('.') == 3:
                    return p
    except Exception:
        pass
    return 'localhost'


def recv_exact(sock, n):
    buf = b''
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise ConnectionError('connection closed')
        buf += c
    return buf


def recv_frame(sock):
    hdr = recv_exact(sock, 4)
    length = struct.unpack('>I', hdr)[0]
    if length <= 0 or length > 20_000_000:
        raise ValueError(f'bad frame length {length}')
    jpeg = recv_exact(sock, length)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('JPEG decode failed')
    return img


def connect(host, port, retries=5, wait=1.0):
    last = None
    for i in range(retries):
        try:
            s = socket.create_connection((host, port), timeout=5)
            return s
        except OSError as e:
            last = e
            print(f'[WARN] connect {i+1}/{retries} failed: {e}')
            if not _running:
                break
            time.sleep(wait)
    raise SystemExit(f'[ERROR] cannot connect to {host}:{port}: {last}')


# ----------------------------------------------------------------------
# 预处理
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


def preprocess_frame(bgr, m1=None, m2=None):
    """BGR(640x384) -> (1,3,384,640) float32 = (RGB-mean)/std。"""
    if m1 is not None:
        bgr = cv2.remap(bgr, m1, m2, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - MEAN) / STD
    return rgb.transpose(2, 0, 1)[None]  # (1,3,H,W)


# ----------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------
def label_to_bgr(argmax, pal_rgb):
    """argmax HxW (int) -> BGR 彩色图 HxWx3（palette 存 RGB，输出前翻到 BGR）。"""
    pal = np.asarray([(c[2], c[1], c[0]) for c in pal_rgb], np.uint8)
    return pal[argmax]


def overlay_seg(frame_bgr, argmax, pal_rgb, alpha=0.55, skip_class=None):
    """把分割 argmax 半透明叠加到原图。skip_class 指定的类不叠加（如动态背景0）。"""
    h, w = argmax.shape[:2]
    color = label_to_bgr(argmax, pal_rgb)
    out = frame_bgr.copy()
    if skip_class is not None:
        mask = (argmax != skip_class)
    else:
        mask = np.ones((h, w), bool)
    out[mask] = (out[mask].astype(np.float32) * (1 - alpha) +
                 color[mask].astype(np.float32) * alpha).astype(np.uint8)
    return out


def draw_bev_pip(frame_bgr, bev_color_bgr, size=224, alpha=0.7):
    """把 BEV 彩色图作为右下角 PIP 叠加到相机帧。"""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    s = min(size, w // 2, h)
    small = cv2.resize(bev_color_bgr, (s, s), interpolation=cv2.INTER_NEAREST)
    x0, y0 = w - s - 10, h - s - 10
    roi = out[y0:y0 + s, x0:x0 + s].astype(np.float32)
    out[y0:y0 + s, x0:x0 + s] = (roi * (1 - alpha) +
                                 small.astype(np.float32) * alpha).astype(np.uint8)
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + s + 1, y0 + s + 1),
                  (255, 255, 255), 2)
    return out


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def run_once(session, bgr, m1, m2, img2lidar):
    x = preprocess_frame(bgr, m1, m2)
    out = session.run(None, {'input': x, 'img2lidar': img2lidar})
    return {o.name: v for o, v in zip(session.get_outputs(), out)}


def make_video(out_dir, prefix, ts, fps, size):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f'{prefix}_{ts}.mp4')
    wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    return wr, p


def normalize_frame(bgr, w=640, h=384):
    """任意分辨率 BGR 帧 -> (h,w)，与标定/训练输入一致。"""
    if bgr.shape[:2] != (h, w):
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    return bgr


def _draw_win_labels(static_over, dyn_over, bev_big):
    cv2.putText(static_over, 'STATIC seg overlay',
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(dyn_over, 'DYNAMIC seg overlay',
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(bev_big, 'BEV OCC',
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def show_windows(wins, static_over, dyn_over, bev_big):
    """三窗口同步预览；返回按键值（q/ESC=退出）。无窗口时返回 0。"""
    if not wins:
        return 0
    _draw_win_labels(static_over, dyn_over, bev_big)
    cv2.imshow(wins['static'], static_over)
    cv2.imshow(wins['dynamic'], dyn_over)
    cv2.imshow(wins['bev'], bev_big)
    return cv2.waitKey(1) & 0xFF


def main():
    ap = argparse.ArgumentParser(description='BEVOCC realtime ONNX inference')
    ap.add_argument('--onnx', default='work_dirs/bevocc_seg_baseline/'
                                      'epoch_10_dyncalib.onnx')
    ap.add_argument('--calib', default='tools/post_process_for_onnx/calib.npz')
    ap.add_argument('--img2lidar',
                    default='tools/post_process_for_onnx/onnx_input.json')
    ap.add_argument('--host', default=None)
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--out-dir', default='bevocc_videos')
    ap.add_argument('--image', default=None,
                    help='single image debug mode (no stream)')
    ap.add_argument('--video', default=None,
                    help='replay a saved raw_*.mp4 (offline model A/B, '
                         'same preproc as live)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--no-display', action='store_true')
    ap.add_argument('--no-undistort', action='store_true')
    ap.add_argument('--out-fps', type=float, default=15.0)
    ap.add_argument('--bev-pip-size', type=int, default=224)
    args = ap.parse_args()

    if args.image and args.video:
        print('[ERROR] use --image OR --video, not both'); sys.exit(1)

    if ort is None:
        print('[ERROR] onnxruntime not installed'); sys.exit(1)
    if not os.path.exists(args.onnx):
        print('[ERROR] onnx not found:', args.onnx); sys.exit(1)
    if not os.path.exists(args.img2lidar):
        print('[ERROR] img2lidar json not found:', args.img2lidar); sys.exit(1)

    print('[INFO] loading ONNX:', args.onnx)
    session = ort.InferenceSession(
        args.onnx, providers=['CPUExecutionProvider'])
    print('[INFO] providers:', session.get_providers())

    i2l = np.asarray(json.load(open(args.img2lidar))['img2lidar'],
                     np.float32).reshape(1, 1, 4, 4)
    print('[INFO] img2lidar ready')

    m1 = m2 = None
    if not args.no_undistort and os.path.exists(args.calib):
        m1, m2 = build_undistort_maps(args.calib)
        print('[INFO] undistort maps ready')
    else:
        print('[WARN] undistort disabled (no calib.npz or --no-undistort)')

    fps = args.out_fps
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    mode = 'video' if args.video else ('image' if args.image else 'stream')
    specs = [('static_overlay', (640, 384)), ('static_seg', (640, 384)),
             ('dynamic_overlay', (640, 384)), ('dynamic_seg', (640, 384)),
             ('bevocc_overlay', (640, 384)), ('bevocc', (384, 384))]
    if mode == 'stream':   # 实时流额外保存原始相机帧，供离线回放比较模型
        specs.insert(0, ('raw', (640, 384)))
    writers = {}
    for prefix, size in specs:
        w, p = make_video(out_dir, prefix, ts, fps, size)
        writers[prefix] = w
        print('[INFO] will write', p)

    # 三个同步实时预览窗口：static_overlay / dynamic_overlay / bevocc
    wins = {}
    if not args.no_display:
        titles = ['BEVOCC static overlay (q/ESC quit)',
                  'BEVOCC dynamic overlay', 'BEVOCC BEV occ']
        x = 0
        for t in titles:
            cv2.namedWindow(t, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(t, 480, 360)
            cv2.moveWindow(t, x, 40)  # 横排摆放，避免遮挡
            x += 500
        wins = {'static': titles[0], 'dynamic': titles[1],
                'bev': titles[2]}

    n = 0
    t0 = time.perf_counter()

    def handle_frame(bgr):
        nonlocal n
        preds = run_once(session, bgr, m1, m2, i2l)
        # seg 输出是 1/4 分辨率 (96x160)，取 argmax 后放大回原图尺寸再上色
        static_arg = preds['static_seg_out'][0].argmax(0)
        dyn_arg = preds['dynamic_seg_out'][0].argmax(0)
        static_col = cv2.resize(label_to_bgr(static_arg, STATIC_PALETTE_RGB),
                                (640, 384), interpolation=cv2.INTER_NEAREST)
        dyn_col = cv2.resize(label_to_bgr(dyn_arg, DYNAMIC_PALETTE_RGB),
                             (640, 384), interpolation=cv2.INTER_NEAREST)
        static_arg_big = cv2.resize(static_arg, (640, 384),
                                    interpolation=cv2.INTER_NEAREST)
        dyn_arg_big = cv2.resize(dyn_arg, (640, 384),
                                 interpolation=cv2.INTER_NEAREST)
        static_over = overlay_seg(bgr, static_arg_big, STATIC_PALETTE_RGB)
        dyn_over = overlay_seg(bgr, dyn_arg_big, DYNAMIC_PALETTE_RGB,
                               skip_class=0)  # 动态背景(0)不叠加

        bev_col = label_to_bgr(preds['bev_occ_out'][0].argmax(0),
                               BEV_PALETTE_RGB)
        bev_big = cv2.resize(bev_col, (384, 384),
                             interpolation=cv2.INTER_NEAREST)
        bev_over = draw_bev_pip(bgr, bev_col, size=args.bev_pip_size)

        writers['static_overlay'].write(static_over)
        writers['static_seg'].write(static_col)
        writers['dynamic_overlay'].write(dyn_over)
        writers['dynamic_seg'].write(dyn_col)
        writers['bevocc_overlay'].write(bev_over)
        writers['bevocc'].write(bev_big)
        n += 1
        return static_over, dyn_over, bev_over, bev_big

    # ---- 单图调试 ----
    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            print('[ERROR] cannot read', args.image); sys.exit(1)
        h, w = bgr.shape[:2]
        if (w, h) != (640, 384):
            bgr = cv2.resize(bgr, (640, 384))
        static_over, dyn_over, bev_over, bev_big = handle_frame(bgr)
        print(f'[OK] single image processed, frame count 1')
        cv2.imwrite(os.path.join(out_dir, f'check_static_over_{ts}.jpg'),
                    static_over)
        cv2.imwrite(os.path.join(out_dir, f'check_bev_over_{ts}.jpg'),
                    bev_over)
        if wins:
            cv2.imshow(wins['static'], static_over)
            cv2.imshow(wins['dynamic'], dyn_over)
            cv2.imshow(wins['bev'], bev_big)
            print('[INFO] single-image windows open - press any key to close')
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        for k in writers:
            writers[k].release()
        print('[OK] written sample images + empty videos; done')
        return

    # ---- 离线回放 raw_*.mp4（对比不同版本模型，无需现场）----
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print('[ERROR] cannot open video:', args.video); sys.exit(1)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f'[INFO] replay video: {args.video} ({nframes} frames)')
        while _running and (args.limit == 0 or n < args.limit):
            ok, bgr = cap.read()
            if not ok:
                print('[INFO] video ended')
                break
            static_over, dyn_over, bev_over, bev_big = \
                handle_frame(normalize_frame(bgr))
            key = show_windows(wins, static_over, dyn_over, bev_big)
            if key in (ord('q'), 27):
                break
        cap.release()
    # ---- 实时流 ----
    else:
        if args.host is None:
            args.host = get_windows_host()
            print('[INFO] host:', args.host)
        sock = connect(args.host, args.port)
        while _running and (args.limit == 0 or n < args.limit):
            try:
                bgr = recv_frame(sock)
            except Exception as e:
                print('[INFO] stream ended/lost:', e)
                break
            # 服务端若在 1200x720 校准模式：等比例缩回 640x384（与 K 一致）
            bgr = normalize_frame(bgr)
            if 'raw' in writers:   # 保存原始相机帧（去畸变前），供离线回放
                writers['raw'].write(bgr)
            static_over, dyn_over, bev_over, bev_big = handle_frame(bgr)
            key = show_windows(wins, static_over, dyn_over, bev_big)
            if key in (ord('q'), 27):
                break
        if sock is not None:
            sock.close()

    if wins:
        cv2.destroyAllWindows()
    for k in writers:
        writers[k].release()
    print(f'[INFO] done. frames={n} in {time.perf_counter()-t0:.1f}s -> '
          f'{out_dir}')


if __name__ == '__main__':
    main()
