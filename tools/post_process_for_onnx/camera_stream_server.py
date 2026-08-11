#!/usr/bin/env python3
"""Windows-side camera capture, sends JPEG frames to WSL via TCP.

Run on Windows (PowerShell / CMD):
    python camera_stream_server.py

    # Debug ROI (shows camera feed, server NOT started)
    python camera_stream_server.py --debug-roi

    # With ROI crop (center_x, center_y, w, h)
    python camera_stream_server.py --roi 320,240,320,240
"""

import argparse
import signal
import socket
import struct
import sys
import time

import cv2
import numpy as np


_running = True


def _signal_handler(signum, frame):
    global _running
    _running = False
    print('\n[INFO] Shutting down...')


signal.signal(signal.SIGINT, _signal_handler)


def _debug_roi(cap: cv2.VideoCapture, roi_ccwh, actual_w: int, actual_h: int):
    """Show camera feed with ROI overlay for setting crop region."""
    # Build window title with ROI info
    if roi_ccwh is not None:
        cx, cy, rw, rh = roi_ccwh
        roi_str = f'ROI=[{cx},{cy},{rw},{rh}]'
    else:
        roi_str = 'ROI=none'
    window_name = f'Camera {actual_w}x{actual_h}  {roi_str}  (Press q/ESC to exit)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # Enforce aspect ratio by tracking last valid size
    aspect = actual_w / actual_h
    _win_state = {'w': actual_w, 'h': actual_h}
    cv2.resizeWindow(window_name, _win_state['w'], _win_state['h'])

    print('[INFO] Debug ROI mode: showing camera feed, server NOT started')
    print('[INFO] Press "q" or ESC to exit')

    while _running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        if roi_ccwh is not None:
            cx, cy, rw, rh = roi_ccwh
            x1, y1 = int(cx - rw / 2), int(cy - rh / 2)
            cv2.rectangle(frame, (x1, y1), (x1 + rw, y1 + rh), (0, 255, 0), 2)

        cv2.imshow(window_name, frame)

        # Force correct aspect ratio on resize
        rect = cv2.getWindowImageRect(window_name)
        if rect is not None:
            cur_w, cur_h = rect[2], rect[3]
            if cur_w != _win_state['w'] or cur_h != _win_state['h']:
                # User resized — correct the height to match aspect ratio
                corrected_h = int(cur_w / aspect)
                cv2.resizeWindow(window_name, cur_w, corrected_h)
                _win_state['w'] = cur_w
                _win_state['h'] = corrected_h

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Camera TCP stream server')
    parser.add_argument('--port', type=int, default=9999)
    parser.add_argument('--camera-id', type=int, default=0)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--roi', type=str, default=None,
                        help='ROI crop: center_x,center_y,width,height (e.g. 320,240,320,240)')
    parser.add_argument('--debug-roi', action='store_true',
                        help='Show camera feed with ROI overlay (server NOT started)')
    parser.add_argument('--jpeg-quality', type=int, default=80,
                        help='JPEG quality 0-100 (lower=smaller+faster)')
    args = parser.parse_args()

    # Parse ROI (center_x, center_y, width, height)
    roi_ccwh = None
    if args.roi is not None:
        parts = [int(v.strip()) for v in args.roi.split(',')]
        if len(parts) != 4:
            print('[ERROR] --roi must be: center_x,center_y,width,height')
            sys.exit(1)
        roi_ccwh = tuple(parts)  # (cx, cy, w, h)
        # Convert to (x, y, w, h) for cv2 cropping
        cx, cy, rw, rh = roi_ccwh
        roi = (int(cx - rw / 2), int(cy - rh / 2), rw, rh)

    cap = cv2.VideoCapture(args.camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f'[ERROR] Cannot open camera {args.camera_id}')
        sys.exit(1)

    # Read NATIVE resolution BEFORE any cap.set() calls
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f'[INFO] Camera native resolution: {native_w}x{native_h} @ {native_fps:.0f} FPS')

    # Apply requested resolution (downscale done by camera driver if supported)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_w != args.width or actual_h != args.height:
        print(f'[WARN] Camera did not accept {args.width}x{args.height}, '
              f'using {actual_w}x{actual_h}')
    else:
        print(f'[INFO] Capture resolution: {actual_w}x{actual_h}')

    if roi_ccwh is not None:
        cx, cy, rw, rh = roi_ccwh
        print(f'[INFO] ROI crop: center=({cx},{cy}) size={rw}x{rh}')

    # Debug ROI mode: preview only, no server
    if args.debug_roi:
        _debug_roi(cap, roi_ccwh, actual_w, actual_h)
        cap.release()
        return

    # ---------- Normal mode: start TCP server ----------
    print(f'[INFO] Listening on 0.0.0.0:{args.port} ...')

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', args.port))
    server.listen(1)

    global _running
    while _running:
        server.settimeout(1.0)  # short timeout → responsive Ctrl+C
        try:
            conn, addr = server.accept()
        except socket.timeout:
            continue

        print(f'[INFO] Client connected: {addr}')
        conn.settimeout(10)

        try:
            while _running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Crop if ROI configured
                if roi is not None:
                    x, y, w, h = roi
                    frame = frame[y:y + h, x:x + w]

                ok, jpeg = cv2.imencode('.jpg', frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                if not ok:
                    continue

                data = jpeg.tobytes()
                conn.sendall(struct.pack('>I', len(data)) + data)
        except (ConnectionResetError, BrokenPipeError, socket.timeout,
                ConnectionAbortedError):
            print('[INFO] Client disconnected')
        finally:
            conn.close()

    print('[INFO] Server stopped')
    cap.release()
    server.close()


if __name__ == '__main__':
    main()

