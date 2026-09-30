#!/usr/bin/env python3
# ------------------------------------------------------------------------
# record_scene.py — 纯采集录制当前场景（不做推理），输出 640x384 (HxW=384x640)
#
# 用途：以当前相机安装位置录一段 ~N 秒的场景原视频，供之后离线回放/验证。
#   - 任意来源分辨率(如 1200x720)都会等缩到 640x384(INTER_AREA)，与模型画布一致
#     （= raw_*.mp4 的口径：去畸变前的相机帧）。
#   - 不跑模型，采集能跟上服务端实时帧率。
#
# 用法：
#   python tools/post_process_for_onnx/record_scene.py \
#       [--duration 600] [--out-dir bevocc_videos] [--host <win-ip>] [--port 9999]
# 按键： q/ESC 提前结束（正常到时长自动停）
# ------------------------------------------------------------------------
import argparse
import os
import signal
import socket
import struct
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np

_running = True
_W, _H = 640, 384


def _sig(signum, frame):
    global _running
    _running = False


signal.signal(signal.SIGINT, _sig)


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
            raise ConnectionError('closed')
        b += c
    return b


def recv_frame(sock):
    L = struct.unpack('>I', recv_exact(sock, 4))[0]
    if L <= 0 or L > 20_000_000:
        raise ValueError(f'bad length {L}')
    jpeg = recv_exact(sock, L)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('decode failed')
    return img


def normalize(frame):
    if frame.shape[:2] != (_H, _W):
        frame = cv2.resize(frame, (_W, _H), interpolation=cv2.INTER_AREA)
    return frame


def main():
    ap = argparse.ArgumentParser(description='record scene video (640x384)')
    ap.add_argument('--duration', type=float, default=600.0,
                    help='record seconds (default 600 = 10 min)')
    ap.add_argument('--out-dir', default='bevocc_videos')
    ap.add_argument('--host', default=None)
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--no-display', action='store_true')
    args = ap.parse_args()

    host = args.host or get_windows_host()
    print(f'[INFO] connecting {host}:{args.port} ...')
    sock = socket.create_connection((host, args.port), timeout=10)
    print('[INFO] connected, measuring fps for ~1.5s ...')
    # 估帧率 + 建立 writer
    t0 = time.perf_counter()
    n0 = 0
    while time.perf_counter() - t0 < 1.5:
        try:
            recv_frame(sock)
            n0 += 1
        except Exception as e:
            print('[ERROR]', e)
            return
    fps = max(n0 / (time.perf_counter() - t0), 1.0)
    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(args.out_dir, f'raw_scene_{ts}.mp4')
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'),
                         fps, (_W, _H))
    print(f'[INFO] est fps={fps:.1f} -> write {path}  (HxW={_H}x{_W}) '
          f'for {args.duration:.0f}s')

    win = None
    if not args.no_display:
        win = f'REC 640x384 (q/ESC stop)'
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(win, _W, _H)

    t_start = time.perf_counter()
    n = 0
    while _running and time.perf_counter() - t_start < args.duration:
        try:
            frame = normalize(recv_frame(sock))
        except Exception as e:
            print('[INFO] stream ended:', e)
            break
        wr.write(frame)
        n += 1
        if win is not None:
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
        if n % (int(fps) * 30) == 0:
            el = time.perf_counter() - t_start
            print(f'[INFO] {n} frames, {el:.0f}s / {args.duration:.0f}s '
                  f'({n / el:.1f} fps)')

    wr.release()
    sock.close()
    if win is not None:
        cv2.destroyAllWindows()
    el = time.perf_counter() - t_start
    print(f'[INFO] done: {n} frames in {el:.0f}s -> {path} '
          f'(video len {n / fps:.0f}s @ {fps:.1f}fps)')


if __name__ == '__main__':
    main()
