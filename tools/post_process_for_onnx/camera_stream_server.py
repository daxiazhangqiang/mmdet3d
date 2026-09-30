#!/usr/bin/env python3
"""Windows-side camera capture, sends JPEG frames to WSL via TCP.

Frame processing: EQUAL-SCALE resize with HORIZONTAL-only crop (keep bottom).

Goal: keep as much of the BOTTOM (near-field) rows as possible and never cut
near objects, while keeping horizontal FOV >= ~50 deg.

Why not center-crop / letterbox:
  - 1280x720 (16:9) is WIDER than the model canvas 640x384 (5:3). We cannot
    fill 640x384 from the full 1280x720 without either stretching vertically
    or cropping.
  - To stay EQUAL-SCALE (no distortion), crop the extra width from the LEFT and
    RIGHT ends only, then uniformly downscale the remaining region to 640x384.
  - Vertical rows are NEVER dropped (bottom aligned), so the near ground at the
    bottom of the image is fully preserved.

Scheme (per frame):
  1. take a region of the source frame that has the model's aspect ratio:
       region_h = round(H_src * --roi-vfrac)   (bottom aligned, default keeps
                                                 ALL rows: vfrac=1.0)
       region_w = region_h * (W_canvas / H_canvas)   (=1200 for 720p@640x384)
     horizontal region is centered (only left/right ends are trimmed).
  2. equal-scale resize that region -> canvas (640x384).
  Optional --roi-vfrac<1 biases the view downward (drops some top rows, keeps
  bottom): helps zoom toward the near field while staying >=~50 deg H FOV.

Run on Windows (PowerShell / CMD):
    # Recommended: full vertical kept, horizontal ends trimmed, then equal-scale
    python camera_stream_server.py
    # Bias toward bottom (e.g. keep bottom 85% rows, drop sky/top):
    python camera_stream_server.py --roi-vfrac 0.85
    # Center-crop a WxH region and send it at NATIVE resolution (no resize to
    # canvas; WSL receiver rescales to its 640x384 canvas itself):
    python camera_stream_server.py --center-crop 648x384
    # Debug preview (server NOT started):
    python camera_stream_server.py --debug-roi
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

DEFAULT_CANVAS = (640, 384)   # (W, H) model input


def _signal_handler(signum, frame):
    global _running
    _running = False
    print('\n[INFO] Shutting down...')


signal.signal(signal.SIGINT, _signal_handler)


def bottom_keep_equal_scale(frame, cw, ch, vfrac=1.0):
    """Crop horizontally (keep bottom) so aspect == cw/ch, then equal-scale
    resize to (cw, ch).

    Args:
        frame: source BGR frame (e.g. 1280x720).
        cw, ch: target canvas (e.g. 640, 384).
        vfrac: fraction of source HEIGHT to keep (bottom-aligned, <=1).
    Returns:
        np.ndarray (ch, cw, 3)
    """
    H, W = frame.shape[:2]
    vfrac = float(min(max(vfrac, 0.0), 1.0))
    vh = max(int(round(H * vfrac)), 1)
    # width for the target aspect ratio, clamped to source width
    vw = max(min(int(round(vh * cw / ch)), W), 1)
    x0 = (W - vw) // 2          # trim left/right ends equally
    y1 = H - vh                 # bottom aligned: keep rows [y1, H)
    crop = frame[y1:H, x0:x0 + vw]
    # vw/vh ~ cw/ch, so this is (nearly) equal-scale on both axes
    return cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)


def center_crop_asis(frame, rw, rh):
    """Center-crop rw x rh region, return UNRESIZED (native pixels).

    The WSL receiver resizes whatever it receives to its model canvas
    (640x384), so sending as-is keeps the max native detail of that central
    region (no extra server-side downscale).
    """
    H, W = frame.shape[:2]
    rw, rh = min(rw, W), min(rh, H)
    x0 = (W - rw) // 2
    y0 = (H - rh) // 2
    return frame[y0:y0 + rh, x0:x0 + rw]


def _debug_roi(cap, cw, ch, vfrac, actual_w, actual_h, center_crop=None):
    """Show camera feed with the region that will be used."""
    H = actual_h
    if center_crop is not None:
        rw, rh = center_crop
        x0 = (actual_w - rw) // 2
        y0 = (H - rh) // 2
        x1, y1 = x0 + rw, y0 + rh
        mode_txt = f'center-crop {rw}x{rh} (as-is, no resize)'
    else:
        vh = max(int(round(H * float(vfrac))), 1)
        vw = max(min(int(round(vh * cw / ch)), actual_w), 1)
        x0 = (actual_w - vw) // 2
        y0 = H - vh
        x1, y1 = x0 + vw, H
        mode_txt = f'bottom-keep {vfrac:.2f} | {vw}x{vh} -> {cw}x{ch}'
    name = (f'Camera {actual_w}x{actual_h} -> {mode_txt}  q/ESC exit')
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, max(actual_w, 480), max(actual_h, 320))
    print('[INFO] Debug mode: green rect = region sent')
    print('[INFO] Press "q" or ESC to exit')
    while _running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(frame, mode_txt, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description='Camera TCP stream server '
                                           '(equal-scale, keep bottom)')
    p.add_argument('--port', type=int, default=9999)
    p.add_argument('--camera-id', type=int, default=0)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--canvas', type=str, default='640x384',
                   help='model canvas WxH')
    p.add_argument('--roi-vfrac', type=float, default=1.0,
                   help='fraction of source HEIGHT to keep, bottom-aligned '
                        '(1.0 = keep ALL rows; <1 biases toward near ground)')
    p.add_argument('--center-crop', type=str, default=None,
                   help='center-crop a WxH region and send it at NATIVE '
                        'resolution (no resize to canvas), e.g. 648x384; '
                        'overrides the bottom-keep equal-scale scheme')
    p.add_argument('--debug-roi', action='store_true',
                   help='show preview of region used (server NOT started)')
    p.add_argument('--jpeg-quality', type=int, default=85,
                   help='JPEG quality 0-100 (default 100; higher = sharper, '
                        'bigger payload)')
    args = p.parse_args()

    try:
        cw, ch = (int(x) for x in args.canvas.lower().split('x'))
    except ValueError:
        print('[ERROR] --canvas must be WxH, e.g. 640x384')
        sys.exit(1)

    cap = cv2.VideoCapture(args.camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f'[ERROR] Cannot open camera {args.camera_id}')
        sys.exit(1)

    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'[INFO] Camera native: {native_w}x{native_h} @ '
          f'{cap.get(cv2.CAP_PROP_FPS):.0f} FPS')

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_w != args.width or actual_h != args.height:
        print(f'[WARN] camera used {actual_w}x{actual_h}, not {args.width}x{args.height}')
    else:
        print(f'[INFO] Capture resolution: {actual_w}x{actual_h}')

    # ---- --center-crop: parse native-res as-is region (clamped to source) ----
    cc = None
    if args.center_crop:
        try:
            rw, rh = (int(x) for x in args.center_crop.lower().split('x'))
        except ValueError:
            print('[ERROR] --center-crop must be WxH, e.g. 648x384')
            sys.exit(1)
        rw = max(min(rw, actual_w), 1)
        rh = max(min(rh, actual_h), 1)
        cc = (rw, rh)
        print(f'[INFO] center-crop mode: send {rw}x{rh} at NATIVE resolution '
              '(no resize); WSL receiver rescales to its canvas')

    # region size actually used on source (bottom-keep path)
    vh = max(int(round(actual_h * args.roi_vfrac)), 1)
    vw = max(min(int(round(vh * cw / ch)), actual_w), 1)
    if not 0.0 < args.roi_vfrac <= 1.0:
        print('[ERROR] --roi-vfrac must be in (0, 1]')
        sys.exit(1)
    if cc is None:
        # 经验警示：水平 FOV >= 50° 需要的 vfrac 下限（用 fx≈988 估算）
        vh_min = int(round(921 * ch / cw))
        if vh < vh_min:
            print(f'[WARN] roi_vfrac={args.roi_vfrac:.2f} -> region {vw}px wide '
                  f'may give <50 deg H-FOV (need vfrac>={vh_min / actual_h:.2f}); '
                  f'near-field preserved but lateral view narrow')
        print(f'[INFO] region on source: {vw}x{vh} (bottom aligned), '
              f'equal-scale -> {cw}x{ch}')
        print(f'[INFO] keeps bottom {args.roi_vfrac:.0%} rows; horizontal FOV '
              f'~ {vw / actual_w:.0%} of full (>=50 deg by design for default)')

    if args.debug_roi:
        _debug_roi(cap, cw, ch, args.roi_vfrac, actual_w, actual_h,
                   center_crop=cc)
        cap.release()
        return

    print(f'[INFO] Listening on 0.0.0.0:{args.port} ...')
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', args.port))
    server.listen(1)

    global _running
    while _running:
        server.settimeout(1.0)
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
                if cc is not None:
                    out = center_crop_asis(frame, rw, rh)
                else:
                    out = bottom_keep_equal_scale(frame, cw, ch, args.roi_vfrac)
                ok, jpeg = cv2.imencode(
                    '.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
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
