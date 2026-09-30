#!/usr/bin/env python3
# ------------------------------------------------------------------------
# calib_capture_checkerboard.py — capture GOOD checkerboard frames from the
# Windows-host ROI stream (640x384) for intrinsic calibration.
#
# Why calibrate on the ROI directly:
#   The host already crops the 1280x720 frame to the [640,384] ROI that is fed
#   to the ONNX. Calibrating on these frames makes K_canvas == K (scale s=1),
#   so no extra native->640x384 intrinsic rescaling is needed.
#
# Works with a FIXED board + hand-held camera (or fixed camera + moving board).
# A frame is saved only when ALL hold:
#   * checkerboard (nx x ny inner corners) detected,
#   * board pose is "steady" (camera holding still ~0.5 s) -> no motion blur,
#   * image is sharp enough (Laplacian variance over board region),
#   * the pose differs enough from the last saved one (no duplicates).
# Usage:
#   Windows:  python tools/post_process_for_onnx/camera_stream_server.py --roi 640,360,640,384
#   WSL:      python projects/BEVOCC/app/calib_capture_checkerboard.py --out calib_frames
#
#   Guidance (shown in window, ASCII only):
#     - move camera SLOWLY to a pose, HOLD ~0.5 s until it auto-saves, next pose
#     - vary pose: tilt up/down/left/right (30-45 deg), rotate, near/far,
#       move board/camera so the board reaches image corners too
#     - keep the board large (>= ~40% of frame) and flat
# ------------------------------------------------------------------------
import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# reuse the stream helpers from stage-1 (import runs no main loop)
from infer_onnx_bevocc_realtime import (  # noqa: E402
    connect, recv_frame, get_windows_host, _running)


def enhance(gray):
    """CLAHE to make checkerboard detection more robust on soft/JPEG frames."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def board_sharpness(gray, corners):
    """Laplacian variance over the checkerboard bounding box (higher=sharper)."""
    c = corners.reshape(-1, 2)
    x0, x1 = int(c[:, 0].min()), int(c[:, 0].max()) + 1
    y0, y1 = int(c[:, 1].min()), int(c[:, 1].max()) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return 0.0
    region = cv2.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0)
    return float(cv2.Laplacian(region, cv2.CV_64F).var())


def main():
    p = argparse.ArgumentParser(
        description='Capture good checkerboard frames from the ROI stream')
    p.add_argument('--host', default=None)
    p.add_argument('--port', type=int, default=9999)
    p.add_argument('--out', default='calib_frames', help='save dir')
    p.add_argument('--nx', type=int, default=9, help='inner corners per row')
    p.add_argument('--ny', type=int, default=6, help='inner corners per col')
    p.add_argument('--target', type=int, default=20)
    p.add_argument('--min-move', type=float, default=25.0,
                   help='min board-center move (px) from last saved pose')
    p.add_argument('--sharp-min', type=float, default=40.0,
                   help='min Laplacian variance of board region')
    p.add_argument('--still-tol', type=float, default=3.0,
                   help='max center drift (px/frame) to consider steady')
    p.add_argument('--still-frames', type=int, default=4,
                   help='consecutive steady frames required before saving')
    args = p.parse_args()

    if args.host is None:
        args.host = get_windows_host()
        print(f'[INFO] auto-detected host: {args.host}')

    os.makedirs(args.out, exist_ok=True)
    pattern = (args.nx, args.ny)
    sock = connect(args.host, args.port)

    win = 'Checkerboard capture (q/ESC quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, 640, 420)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
    n_saved = 0
    last_saved_center = None
    flash_until = 0.0
    t0 = time.perf_counter()
    centers = deque(maxlen=max(args.still_frames + 1, 6))  # per-frame center/None

    def is_steady():
        """Last still_frames frames must all have detected + little drift."""
        vals = list(centers)
        if len(vals) < args.still_frames + 1:
            return False
        tail = vals[-(args.still_frames + 1):]
        if any(v is None for v in tail):
            return False
        pts = np.asarray(tail)
        drift = float(np.abs(np.diff(pts, axis=0)).max())
        return drift <= args.still_tol

    while _running and n_saved < args.target:
        try:
            frame = recv_frame(sock)
        except Exception as e:
            print(f'[INFO] stream lost: {e}')
            break
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            enhance(gray), pattern,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)

        center = None
        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                        criteria)
            center = corners2.reshape(-1, 2).mean(axis=0)
        centers.append(center)

        overlay = frame.copy()
        status, color = 'NO BOARD', (0, 0, 255)
        if found:
            cv2.drawChessboardCorners(overlay, pattern, corners2, found)
            sharp = board_sharpness(gray, corners2)
            moved = (last_saved_center is None) or (
                np.linalg.norm(center - last_saved_center) >= args.min_move)
            if not moved:
                status, color = 'MOVE TO NEXT POSE', (0, 200, 255)
            elif sharp < args.sharp_min:
                status, color = f'BLURRY {sharp:.0f}<{args.sharp_min:.0f} - HOLD STILL', (0, 0, 255)
            elif not is_steady():
                status, color = 'MOVING - HOLD STILL...', (0, 200, 255)
            else:
                path = os.path.join(args.out, f'calib_{n_saved:03d}.jpg')
                cv2.imwrite(path, frame)
                n_saved += 1
                last_saved_center = center
                flash_until = time.perf_counter() + 0.7
                status = f'SAVED {n_saved}/{args.target}  (sharp {sharp:.0f})'
                color = (0, 255, 0)

        now = time.perf_counter()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        if now < flash_until:
            color = (0, 255, 0)
        cv2.putText(overlay, f'CALIB | {status}', (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(overlay,
                    'hold camera STILL ~0.5s at each pose; tilt + vary distance',
                    (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (180, 180, 180), 1)
        cv2.imshow(win, overlay)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

    cv2.destroyAllWindows()
    sock.close()
    print(f'[INFO] done in {time.perf_counter()-t0:.1f}s: saved '
          f'{n_saved} frames -> {args.out}')


if __name__ == '__main__':
    main()
