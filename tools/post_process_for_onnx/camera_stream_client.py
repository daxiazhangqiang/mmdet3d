#!/usr/bin/env python3
"""Receive camera frames from Windows via TCP, display and save video.

Usage (WSL side):
    python infer_onnx_for_camera.py --out-dir ./camera_videos

Windows side (run first in PowerShell):
    python camera_stream_server.py --port 9999
"""

import argparse
import os
import signal
import socket
import struct
import subprocess
import sys
from datetime import datetime

# Suppress Qt font warnings from conda-packaged OpenCV (cosmetic only)
import cv2
import numpy as np

_running = True


def _signal_handler(signum, frame):
    global _running
    _running = False
    print('\n[INFO] Shutting down...')


signal.signal(signal.SIGINT, _signal_handler)


def _get_windows_host() -> str:
    """Auto-detect Windows host IP from WSL via default route gateway."""
    try:
        result = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True, text=True, timeout=3)
        for line in result.stdout.splitlines():
            parts = line.split()
            if 'via' in parts or 'dev' in parts:
                # Extract the gateway or first IP-like field
                for p in parts:
                    if p.count('.') == 3:
                        return p
    except Exception:
        pass
    return 'localhost'  # fallback


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes from socket."""
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('Connection closed')
        buf += chunk
    return buf


def _recv_frame(sock: socket.socket) -> np.ndarray:
    """Receive one JPEG frame: 4-byte BE length + JPEG data -> numpy (BGR)."""
    header = _recv_exact(sock, 4)
    length = struct.unpack('>I', header)[0]
    jpeg_bytes = _recv_exact(sock, length)
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Failed to decode JPEG frame')
    return frame


def main():
    parser = argparse.ArgumentParser(
        description='Receive camera stream from Windows via TCP')
    parser.add_argument('--out-dir', required=True,
                        help='Directory to save recorded video')
    parser.add_argument('--port', type=int, default=9999,
                        help='TCP port (must match Windows server)')
    parser.add_argument('--host', default=None,
                        help='Windows server host (auto-detect from WSL if not set)')
    args = parser.parse_args()

    # Auto-detect Windows host IP from WSL
    if args.host is None:
        args.host = _get_windows_host()
        print(f'[INFO] Auto-detected Windows host: {args.host}')

    # Check DISPLAY
    if not os.environ.get('DISPLAY'):
        print('[WARN] DISPLAY not set. Please install X server on Windows '
              '(e.g. VcXsrv, GWSL, X410) and set DISPLAY=:0')

    # Connect to Windows camera server
    print(f'[INFO] Connecting to {args.host}:{args.port} ...')
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    try:
        sock.connect((args.host, args.port))
    except (ConnectionRefusedError, socket.timeout) as e:
        print(f'[ERROR] Cannot connect: {e}')
        print('[HINT] Run on Windows first: python camera_stream_server.py')
        sys.exit(1)

    print('[INFO] Connected, receiving frames...')

    # Read first frame to determine resolution
    try:
        first_frame = _recv_frame(sock)
    except (ConnectionError, ValueError) as e:
        print(f'[ERROR] Failed to receive first frame: {e}')
        sock.close()
        sys.exit(1)

    frame_h, frame_w = first_frame.shape[:2]
    record_fps = 30.0
    print(f'[INFO] Frame size: {frame_w}x{frame_h}, recording @ {record_fps:.0f} FPS')

    # Setup output video
    os.makedirs(args.out_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    video_path = os.path.join(args.out_dir, f'{timestamp}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_path, fourcc, record_fps, (frame_w, frame_h))
    if not writer.isOpened():
        print(f'[ERROR] Cannot open video writer for {video_path}')
        sock.close()
        sys.exit(1)

    print(f'[INFO] Recording to: {video_path}')
    print('[INFO] Press "q", ESC or Ctrl+C to stop')

    window_name = f'Camera {frame_w}x{frame_h} (q/ESC/Ctrl+C to quit)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window_name, max(frame_w, 400), max(frame_h, 300))
    # Enforce minimum visible size
    cv2.resizeWindow(window_name, max(frame_w, 400), max(frame_h, 300))

    # Write and show first frame
    writer.write(first_frame)
    cv2.imshow(window_name, first_frame)
    frame_count = 1

    # Main loop
    global _running
    while _running:
        try:
            frame = _recv_frame(sock)
        except (ConnectionError, ValueError, socket.timeout):
            print('[INFO] Stream ended or connection lost')
            break

        frame_count += 1
        writer.write(frame)
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    # Cleanup
    sock.close()
    writer.release()
    cv2.destroyAllWindows()

    duration = frame_count / record_fps
    print(f'[INFO] Recorded {frame_count} frames ({duration:.1f}s) to {video_path}')


if __name__ == '__main__':
    main()
