#!/usr/bin/env python3
"""Real-time ONNX inference on camera stream (Windows → WSL via TCP).

Usage (WSL side):
    python infer_onnx_realtime.py --out-dir ./camera_videos

Windows side (run first):
    python camera_stream_server.py --port 9999
"""

import argparse
import collections
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime

os.environ['QT_QPA_FONTDIR'] = '/usr/share/fonts'

import cv2
import numpy as np
import onnxruntime as ort

# ---- Import decode/visualize helpers from post_process_onnx ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from post_process_onnx import (  # noqa: E402
    _preprocess_image, _flatten_outputs,
    _decode_obstacle_outputs, _decode_pose_outputs, _decode_face_outputs,
    _draw_coco_skeleton, _draw_face_keypoints,
    COCO_SKELETON, COCO_CLASSES, FACE_KPT_COLORS_BGR,
    DEVICE_PROVIDER_MAP, DEFAULT_ONNX,
)


_running = True


def _signal_handler(signum, frame):
    global _running
    _running = False
    print('\n[INFO] Shutting down...')


signal.signal(signal.SIGINT, _signal_handler)


def _get_windows_host() -> str:
    try:
        result = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True, text=True, timeout=3)
        for line in result.stdout.splitlines():
            for p in line.split():
                if p.count('.') == 3:
                    return p
    except Exception:
        pass
    return 'localhost'


def _recv_exact(sock, n):
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('Connection closed')
        buf += chunk
    return buf


def _recv_frame(sock):
    header = _recv_exact(sock, 4)
    length = struct.unpack('>I', header)[0]
    jpeg_bytes = _recv_exact(sock, length)
    return cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)


class FPSCounter:
    """Moving-average FPS tracker."""
    def __init__(self, window=30):
        self._times = collections.deque(maxlen=window)

    def tick(self):
        self._times.append(time.perf_counter())

    @property
    def fps(self):
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


def _draw_results(img_bgr, results, task_label, color, fps, kpt_vis_thr=0.5):
    """Draw bboxes, keypoints, labels and FPS on image (in-place)."""
    all_kpts = []
    all_kpt_scores = []

    for res in results:
        x1, y1, x2, y2 = [int(v) for v in res['bbox']]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)

        parts = []
        if 'label' in res and 0 <= res['label'] < len(COCO_CLASSES):
            parts.append(COCO_CLASSES[res['label']])
        if 'score' in res:
            parts.append(f'{res["score"]:.2f}')
        if parts:
            cv2.putText(img_bgr, ' '.join(parts), (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        if 'keypoints' in res:
            all_kpts.append(np.asarray(res['keypoints'], dtype=np.float32))
            all_kpt_scores.append(np.asarray(
                res.get('keypoint_scores', np.ones(res['keypoints'].shape[0])),
                dtype=np.float32))

    if all_kpts:
        kpts_stack = np.stack(all_kpts, axis=0)
        vis_stack = np.stack(all_kpt_scores, axis=0)
        # Threshold vis: set below-threshold to 0 so skeleton/circles match score display
        vis_stack[vis_stack < kpt_vis_thr] = 0.0
        n_kpts = kpts_stack.shape[1]
        if n_kpts == 17:
            _draw_coco_skeleton(img_bgr, kpts_stack, vis_stack, bbox_color=color)
        elif n_kpts == 5:
            _draw_face_keypoints(img_bgr, kpts_stack, vis_stack)
        else:
            for kpts, sc in zip(all_kpts, all_kpt_scores):
                for kp, ks in zip(kpts, sc):
                    if float(ks) > kpt_vis_thr:
                        cv2.circle(img_bgr, (int(kp[0]), int(kp[1])), 2, color, -1)

        # Draw keypoint confidence scores (only above threshold)
        for kpts, sc in zip(all_kpts, all_kpt_scores):
            for kp, ks in zip(kpts, sc):
                v = float(ks)
                if v >= kpt_vis_thr:
                    cv2.putText(img_bgr, f'{v:.1f}',
                                (int(kp[0]) + 3, int(kp[1]) - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.25, color, 1)

    # FPS overlay
    cv2.putText(img_bgr, f'{task_label} | FPS: {fps:.1f}',
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _create_window(name, w, h):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, max(w, 300), max(h, 200))


def main():
    parser = argparse.ArgumentParser(
        description='Real-time ONNX inference on camera stream')
    parser.add_argument('--out-dir', required=True,
                        help='Directory to save recorded video')
    parser.add_argument('--onnx', default=DEFAULT_ONNX,
                        help='Path to ONNX model')
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda', 'tensorrt'],
                        help='ONNX Runtime execution provider')
    parser.add_argument('--port', type=int, default=9999)
    parser.add_argument('--host', default=None)
    parser.add_argument('--score-thr', type=float, default=0.3,
                        help='Score threshold for detections')
    parser.add_argument('--nms-thr', type=float, default=0.4,
                        help='NMS IoU threshold (lower = less overlapping boxes)')
    parser.add_argument('--kpt-vis-thr', type=float, default=0.5,
                        help='Keypoint visibility threshold (higher = only confident kpts)')
    parser.add_argument('--input-size', type=int, default=640,
                        help='Model input size (square)')
    args = parser.parse_args()

    if args.host is None:
        args.host = _get_windows_host()
        print(f'[INFO] Auto-detected Windows host: {args.host}')

    # ---- Load ONNX model ----
    t_load = time.perf_counter()
    providers = DEVICE_PROVIDER_MAP.get(args.device, ['CPUExecutionProvider'])
    print(f'[INFO] Loading ONNX model: {args.onnx}')
    print(f'[INFO] Device={args.device}, providers={providers}')
    session = ort.InferenceSession(args.onnx, providers=providers)
    print(f'[INFO] Actual providers: {session.get_providers()}')
    print(f'[INFO] Model loaded in {(time.perf_counter() - t_load) * 1000:.0f}ms')
    input_name = session.get_inputs()[0].name

    # ---- Warmup: one dummy inference to init CUDA kernels ----
    t_warm = time.perf_counter()
    dummy = np.random.randn(1, 3, args.input_size, args.input_size).astype(np.float32)
    session.run(None, {input_name: dummy})
    print(f'[INFO] CUDA warmup done in {(time.perf_counter() - t_warm) * 1000:.0f}ms')

    # ---- Connect to camera stream ----
    print(f'[INFO] Connecting to {args.host}:{args.port} ...')
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    try:
        sock.connect((args.host, args.port))
    except (ConnectionRefusedError, socket.timeout) as e:
        print(f'[ERROR] Cannot connect: {e}')
        sys.exit(1)
    print('[INFO] Connected')

    # Read first frame to determine camera resolution
    try:
        frame = _recv_frame(sock)
    except Exception as e:
        print(f'[ERROR] Failed to receive first frame: {e}')
        sock.close()
        sys.exit(1)

    cam_h, cam_w = frame.shape[:2]
    print(f'[INFO] Camera resolution: {cam_w}x{cam_h}')

    # ---- Setup recording (FPS set to 30 initially) ----
    os.makedirs(args.out_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    video_path = os.path.join(args.out_dir, f'{timestamp}.mp4')
    writer_orig = cv2.VideoWriter(video_path, fourcc, 30.0, (cam_w, cam_h))
    writer_obt = cv2.VideoWriter(
        os.path.join(args.out_dir, f'{timestamp}_ob.mp4'), fourcc, 30.0, (cam_w, cam_h))
    writer_pose = cv2.VideoWriter(
        os.path.join(args.out_dir, f'{timestamp}_pose.mp4'), fourcc, 30.0, (cam_w, cam_h))
    writer_face = cv2.VideoWriter(
        os.path.join(args.out_dir, f'{timestamp}_face.mp4'), fourcc, 30.0, (cam_w, cam_h))

    for w, name in [(writer_orig, 'original'), (writer_obt, 'obstacle'),
                     (writer_pose, 'pose'), (writer_face, 'face')]:
        if not w.isOpened():
            print(f'[ERROR] Cannot open video writer for {name}')
            sock.close()
            sys.exit(1)

    print(f'[INFO] Recording to: {args.out_dir}/{timestamp}*.mp4')

    # ---- Thread: receive frames continuously, keep latest ----
    latest_frame = [frame]  # mutable container
    recv_lock = threading.Lock()

    def recv_loop():
        global _running
        while _running:
            try:
                f = _recv_frame(sock)
                with recv_lock:
                    latest_frame[0] = f
            except Exception:
                if _running:
                    print('[INFO] Stream ended')
                break

    recv_thread = threading.Thread(target=recv_loop, daemon=True)
    recv_thread.start()

    # ---- Create display windows ----
    win_w, win_h = cam_w // 2, cam_h // 2
    _create_window('Obstacle', win_w, win_h)
    _create_window('Pose', win_w, win_h)
    _create_window('Face', win_w, win_h)

    # ---- FPS counters ----
    fps_infer = FPSCounter()          # pure inference FPS (model only)
    fps_obt = FPSCounter()            # obstacle window display FPS
    fps_pose = FPSCounter()           # pose window display FPS
    fps_face = FPSCounter()           # face window display FPS

    # Mean & std (BGR order since cam gives BGR)
    mean = (123.675, 116.28, 103.53)
    std = (58.395, 57.12, 57.375)

    print('[INFO] Running inference... Press "q", ESC or Ctrl+C to stop')
    global _running

    img_size = (args.input_size, args.input_size)
    frame_idx = 0

    while _running:
        # Grab latest frame (skip intermediate ones)
        with recv_lock:
            current = latest_frame[0].copy()
        frame_idx += 1

        # ---- Preprocess for ONNX ----
        t0 = time.perf_counter()
        # Resize keeping aspect ratio, pad to square
        h, w = current.shape[:2]
        scale = float(args.input_size) / max(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        w_scale, h_scale = new_w / w, new_h / h
        resized = cv2.resize(current, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((args.input_size, args.input_size, 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized.astype(np.float32)
        # BGR → RGB, normalize
        blob = padded[..., ::-1]  # BGR to RGB
        blob = (blob - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        # ---- ONNX inference ----
        outputs = session.run(None, {input_name: blob})
        flat_outputs = _flatten_outputs(outputs)
        fps_infer.tick()  # tick after pure inference
        t1 = time.perf_counter()

        img_meta = {
            'scale_factor': (w_scale, h_scale),
            'img_shape': (h, w),
        }

        # ---- Decode ----
        obt_results = _decode_obstacle_outputs(flat_outputs[:9], img_meta,
                                                score_thr=args.score_thr,
                                                nms_thr=args.nms_thr)
        pose_results = _decode_pose_outputs(flat_outputs[9:24], img_meta,
                                             score_thr=args.score_thr,
                                             nms_thr=args.nms_thr)
        face_results = _decode_face_outputs(flat_outputs[24:], img_meta,
                                             score_thr=args.score_thr,
                                             nms_thr=args.nms_thr)
        t2 = time.perf_counter()

        # ---- FPS tracking (display windows use inference-only rate) ----
        fps_obt.tick()
        fps_pose.tick()
        fps_face.tick()

        # ---- Draw and display ----
        vis_obt = current.copy()
        _draw_results(vis_obt, obt_results, 'Obstacle', (0, 255, 0), fps_infer.fps,
                      kpt_vis_thr=args.kpt_vis_thr)
        cv2.imshow('Obstacle', vis_obt)

        vis_pose = current.copy()
        _draw_results(vis_pose, pose_results, 'Pose', (255, 0, 0), fps_infer.fps,
                      kpt_vis_thr=args.kpt_vis_thr)
        cv2.imshow('Pose', vis_pose)

        vis_face = current.copy()
        _draw_results(vis_face, face_results, 'Face', (0, 0, 255), fps_infer.fps,
                      kpt_vis_thr=args.kpt_vis_thr)
        cv2.imshow('Face', vis_face)

        # ---- Write to video files ----
        writer_orig.write(current)
        writer_obt.write(vis_obt)
        writer_pose.write(vis_pose)
        writer_face.write(vis_face)

        # Status print every 30 frames
        if frame_idx % 30 == 0:
            print(f'[FPS] infer={fps_infer.fps:.1f}  '
                  f'model={(t1 - t0) * 1000:.0f}ms  '
                  f'decode+draw={(t2 - t1) * 1000:.0f}ms')

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    # Cleanup
    _running = False
    recv_thread.join(timeout=2)
    sock.close()
    writer_orig.release()
    writer_obt.release()
    writer_pose.release()
    writer_face.release()
    cv2.destroyAllWindows()

    actual_fps = fps_infer.fps
    print(f'[INFO] Done. Actual inference FPS: {actual_fps:.1f}')
    print(f'[INFO] Videos saved to: {args.out_dir}/{timestamp}*.mp4 (30 FPS metadata)')

    # Re-mux videos to actual FPS for accurate playback timing
    print(f'[INFO] Set correct playback speed ({actual_fps:.0f} FPS):')
    for suffix in ['', '_ob', '_pose', '_face']:
        src = f'{args.out_dir}/{timestamp}{suffix}.mp4'
        dst = f'{args.out_dir}/{timestamp}{suffix}_{actual_fps:.0f}fps.mp4'
        print(f'  ffmpeg -y -i {src} -filter:v "setpts=N/FRAME_RATE/TB" -r {actual_fps:.0f} {dst}')


if __name__ == '__main__':
    main()
