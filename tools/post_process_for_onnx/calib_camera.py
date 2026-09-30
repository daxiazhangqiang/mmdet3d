#!/usr/bin/env python
# ------------------------------------------------------------------------
# calib_camera.py —— USB 相机内外参标定 -> 生成 BEVOCC ONNX 的 img2lidar 输入
#
# 解决的问题：BEVOCC/seg 动态标定 ONNX（epoch_10_dyncalib.onnx）推理需要两个输入
#     input      (1,3,384,640) 归一化 RGB 图像
#     img2lidar  (1,1,4,4)     = inv(viewpad(K_canvas) @ lidar2cam)
#
# 其中：
#     K_canvas : 内参(3x3)，按 640x384 缩放（与训练 ResizeBEVOCC 一致）
#     lidar2cam: 外参(4x4) = inv(T_cam2ego)，把点从 BEV/ego 世界系投到相机
#
# 坐标约定（与模型训练/导出一致）：
#     ego/BEV 世界系：z=0 地面，+x 前进方向，+y 向左，+z 向上（z 向下为负）。
#     BEV 网格落在 position_range x∈[-2.5,5] y∈[-2.5,5]（归一化到 64x64）。
#     img2lidar 的目标坐标系 = 这个 ego 系。请把相机安装成“前视看地面”的固定姿态
#     （约 1.2~1.5m 高，略带俯仰），与 ScanNet 训练分布接近 BEV 才有意义。
#
# 用法：
#   1) 标内参（打印棋盘格，拍 15~20 张不同角度/远近，关掉自动对焦）：
#      python calib_camera.py intrinsics \
#          --images ./calib_imgs --nx 9 --ny 6 --square 25 \
#          --native 1920 1080 --out calib.npz
#   2) 装好相机后量高度/俯仰 -> 生成 ONNX 输入，并做投影校验（关键一步）：
#      python calib_camera.py onnx-input \
#          --npz calib.npz --pitch 25 --z 1.4 --frame frame.jpg
#      （--frame 给一张地面有标线的实拍图，会画出 1m 网格投影，检查是否压在地面/墙根上）
# ------------------------------------------------------------------------
import argparse
import glob
import json
import os

import cv2
import numpy as np

# ---- 与训练/导出一致的画布 ----
CANVAS_W, CANVAS_H = 640, 384
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)


# ======================================================================
# 1) 内参标定（棋盘格）
# ======================================================================
def _load_gray_images(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.jpg')) +
                       glob.glob(os.path.join(path, '*.png')))
    else:
        files = [path]
    imgs = []
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            imgs.append((f, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    return imgs


def calibrate_intrinsics(images_dir, nx=9, ny=6, square_mm=25.0,
                         native=(1920, 1080), out_npz='calib.npz'):
    """OpenCV 棋盘格标定。

    Args:
        images_dir: 存放棋盘格照片的目录（或单张图）。
        nx, ny: 棋盘内角点数（如 9x6）。
        square_mm: 棋盘格边长 mm。
        native: 相机原生分辨率 (W, H)，用于后续缩放到 640x384。
        out_npz: 保存 K / dist / native 的路径。
    """
    objp = np.zeros((ny * nx, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * (square_mm / 1000.0)
    objpoints, imgpoints = [], []
    ok_used = []
    for f, gray in _load_gray_images(images_dir):
        ret, corners = cv2.findChessboardCorners(gray, (nx, ny), None)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        30, 1e-6)
            corners2 = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners2)
            ok_used.append(f)
    if len(objpoints) < 5:
        raise RuntimeError(
            f'只检测到 {len(objpoints)} 张含棋盘格的图，至少需要 ~10 张。'
            '请确认 nx/ny 与棋盘一致、图像清晰、角度多样。')
    print(f'[OK] 使用 {len(objpoints)}/{len(ok_used)} 张图标定内参')
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, _load_gray_images(images_dir)[0][1].shape[::-1],
        None, None)
    print(f'    重投影误差 rms = {ret:.4f} px  (应 < 0.5 较好)')
    print('    K (native 分辨率):')
    print(K)
    print('    dist =', dist.ravel())
    np.savez(out_npz, K=K, dist=dist, native=np.asarray(native, np.int32),
             rms=ret)
    print(f'[OK] 已保存 -> {out_npz}')
    return K, dist


# ======================================================================
# 2) 内参缩放到 640x384 画布
# ======================================================================
def K_scaled_to_canvas(K, native_w, native_h, canvas=(CANVAS_W, CANVAS_H)):
    """keep-ratio 缩放内参到画布（内容左上角锚定、右下补零，同 _preprocess_image）。

    返回 K_canvas(3x3)、s(缩放因子)、content(画布内实际内容尺寸 W,H)。
    """
    cw, ch = canvas
    s = min(cw / native_w, ch / native_h)
    nw, nh = int(round(native_w * s)), int(round(native_h * s))
    Kc = K.astype(np.float64).copy()
    Kc[0] *= s
    Kc[1] *= s          # 缩放 fx/fy/cx/cy（主点不动，因内容锚定左上）
    return Kc, s, (nw, nh)


# ======================================================================
# 3) 外参：由安装几何构造 T_cam2ego（近似，适合支架固定的 USB 相机）
# ======================================================================
def _default_cam2ego_R():
    """相机“水平前视”时（光轴沿 ego +x）的旋转 R0。
    相机轴: +z 前、+x 右、+y 下；ego: +x 前、+y 左、+z 上。
    R0 列 = 相机三轴在 ego 中的坐标。
    """
    return np.array([[0.0, 0.0, 1.0],
                     [-1.0, 0.0, 0.0],
                     [0.0, -1.0, 0.0]])


def T_cam2ego_from_measurement(pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0,
                               cam_pos=(0.0, 0.0, 1.4)):
    """由安装角(°)与相机在 ego 中的位置(米)构造 4x4 T_cam2ego。

    - pitch>0 = 相机向下看（光轴下沉）；roll/yaw 默认 0。
    - cam_pos = 相机光心在 ego 系坐标 (x, y, z)，z 为离地高度。
    建议先给近似值，再用 --frame 画投影网格微调，直到网格压在真实地面上。
    """
    a = np.deg2rad(roll_deg)
    b = np.deg2rad(pitch_deg)
    c = np.deg2rad(yaw_deg)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)],
                   [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0],
                   [np.sin(c), np.cos(c), 0],
                   [0, 0, 1]])
    # 先默认前视姿态，再按 偏航(yaw,绕ego z)@俯仰(pitch,绕ego y)@横滚(roll,绕ego x)
    R = Rz @ Ry @ Rx @ _default_cam2ego_R()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(cam_pos, np.float64)
    return T


# ======================================================================
# 4) 由 T_cam2ego + K_canvas 组装 ONNX 输入 img2lidar
# ======================================================================
def assemble_img2lidar(K_canvas, T_cam2ego):
    """返回 (4,4) img2lidar = inv(viewpad(K_canvas) @ lidar2cam)。"""
    lidar2cam = np.linalg.inv(T_cam2ego)          # ego/lidar -> camera
    viewpad = np.eye(4)
    viewpad[:3, :3] = K_canvas
    lidar2img = viewpad @ lidar2cam                # ego/lidar -> 像素
    img2lidar = np.linalg.inv(lidar2img)           # 像素射线 -> ego/lidar
    return img2lidar


# ======================================================================
# 5) 校验：把地面 1m 网格投影到实拍图上，人工确认外参对不对
# ======================================================================
def draw_ground_grid_overlay(frame_bgr, K_canvas, T_cam2ego,
                             xrange=(-1, 4), yrange=(-2, 2), step=1.0,
                             z=0.0):
    """在 ego 地面(z)上画网格并投影回图像，用于肉眼校验外参。"""
    img = frame_bgr.copy()
    lidar2img = np.eye(4)
    lidar2img[:3, :3] = K_canvas
    lidar2img = lidar2img @ np.linalg.inv(T_cam2ego)

    def proj(x, y, zz=z):
        p = lidar2img @ np.array([x, y, zz, 1.0])
        if abs(p[2]) < 1e-6:
            return None
        u = p[0] / p[2]
        v = p[1] / p[2]
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            return int(u), int(v)
        return None

    xs = np.arange(xrange[0], xrange[1] + step, step)
    ys = np.arange(yrange[0], yrange[1] + step, step)
    for x in xs:
        a = proj(x, yrange[0])
        b = proj(x, yrange[1])
        if a and b:
            cv2.line(img, a, b, (0, 255, 0), 1)
    for y in ys:
        a = proj(xrange[0], y)
        b = proj(xrange[1], y)
        if a and b:
            cv2.line(img, a, b, (0, 255, 0), 1)
    # 画 ego 原点与 +x(前)/+y(左) 轴（红色 x 轴 1m、蓝色 y 轴 1m）
    o = proj(0, 0)
    if o:
        cv2.circle(img, o, 4, (0, 0, 255), -1)
    for d, color in [((1, 0), (0, 0, 255)), ((0, 1), (255, 0, 0))]:
        e = proj(d[0], d[1])
        if o and e:
            cv2.line(img, o, e, color, 2)
    return img


# ======================================================================
# 6) 视觉外参标定（PnP）：棋盘格平铺在 ego 地面，只需卷尺量 3 个角点
# ======================================================================
def _detect_checker_corners(image, nx, ny):
    """返回 (True, corners) 亚像素角点，或 (False, None)。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    ok, corners = cv2.findChessboardCorners(
        g, (nx, ny),
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return False, None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
    c2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return True, c2


def T_cam2ego_from_pnp(image_path, nx, ny, K, dist,
                       origin_ego, x_corr_ego=None, y_corr_ego=None,
                       square_m=None, board_yaw_deg=0.0,
                       corners_canvas=None):
    """棋盘格平放地面 + 卷尺量角点 -> solvePnP 求相机 6-DOF 外参。

    只需要卷尺（cm 精度），不需要任何角度测量设备。量测方式二选一：
      A) 量 3 个相邻内角点的 ego(x, y)（最稳，任意朝向）：
          origin_ego : 内角点 (row0, col0)
          x_corr_ego : 内角点 (row0, col1)（沿列方向一格）
          y_corr_ego : 内角点 (row1, col0)（沿行方向一格）
      B) 只量 1 个角点 + 已知格边长/朝向（省事，需把棋盘边对齐 ego +x 基准线）：
          square_m      : 实测每格边长 m（如 0.026）
          board_yaw_deg : 棋盘列方向相对 ego +x 的偏角（对齐时为 0）
      solvePnP 一次性解出含 roll/pitch/yaw 的完整位姿。

    Returns:
        (T_cam2ego(4x4), mean_reproj_px, pitch_deg, yaw_deg)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'cannot read image: {image_path}')
    h, w = img.shape[:2]
    if corners_canvas is not None:
        # 外部传入的角点（已在 K 对应的 640x384 像素坐标系），跳过图像内检测。
        # 适合：在高分辨率(如1200x720)帧上检测更稳，再 ÷(1200/640) 映射回来。
        c2 = np.asarray(corners_canvas, np.float64).reshape(-1, 1, 2)
        print(f'[INFO] PnP uses {len(c2)} provided corners (canvas {w}x{h})')
    else:
        ok, c2 = _detect_checker_corners(img, nx, ny)
        if not ok:
            raise RuntimeError(f'{image_path}: 未检测到 {nx}x{ny} 棋盘格')
        print(f'[INFO] PnP image: {image_path} ({w}x{h})')

    O = np.asarray(origin_ego, np.float64)
    if x_corr_ego is not None and y_corr_ego is not None:
        ex = np.asarray(x_corr_ego, np.float64) - O   # 列方向一格向量
        ey = np.asarray(y_corr_ego, np.float64) - O   # 行方向一格向量
    elif square_m is not None:
        yaw = np.deg2rad(board_yaw_deg)
        ex = square_m * np.array([np.cos(yaw), np.sin(yaw)])   # 列方向
        ey = square_m * np.array([-np.sin(yaw), np.cos(yaw)])  # 行方向(+y 左)
        print(f'[INFO] 由 square={square_m*1000:.0f}mm, board_yaw={board_yaw_deg}° '
              f'自动生成 x/y 邻角（省去量 2 个角点）')
    else:
        raise ValueError('需提供 x_corr+y_corr，或 square_m(+board_yaw)')
    if np.linalg.norm(ex) < 1e-6 or np.linalg.norm(ey) < 1e-6:
        raise ValueError('origin 与 x/y 角点不能重合')

    def _obj_scan(start_r, step_r, start_c, step_c):
        """把检测顺序(k: row-major)映射到晶格：从(start_r,start_c)出发，
        行方向 step_r、列方向 step_c 各 ±1，共 16 种扫描方向。"""
        pts = []
        for r in range(ny):
            rr = start_r + r * step_r
            for c in range(nx):
                cc = start_c + c * step_c
                p = O + cc * ex + rr * ey
                pts.append([p[0], p[1], 0.0])
        return np.asarray(pts, np.float64).reshape(-1, 1, 3)

    # 16 种扫描方向都解一遍：真正的检测<->晶格对应误差≈0；
    # 平面目标只会留下“绕竖直轴 180°”的镜像歧义（误差也≈0），靠下方先验消除。
    cands = []
    for sr in (0, ny - 1):
        for sc in (0, nx - 1):
            for sgn_r in (1, -1):
                for sgn_c in (1, -1):
                    objp = _obj_scan(sr, sgn_r, sc, sgn_c)
                    okp, rvec, tvec = cv2.solvePnP(
                        objp, c2, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
                    err = float(np.linalg.norm(
                        proj.reshape(-1, 2) - c2.reshape(-1, 2), axis=1).mean())
                    Rc, _ = cv2.Rodrigues(rvec)
                    Tw2c = np.eye(4)
                    Tw2c[:3, :3] = Rc
                    Tw2c[:3, 3] = tvec.ravel()
                    Tc = np.linalg.inv(Tw2c)
                    cands.append((err, Tc, (sr, sgn_r, sc, sgn_c)))

    # 消歧先验：“相机在地面之上(z>0)” + “ego 原点设在你相机正下方附近”。
    # 在误差相近(<=best+0.2px)且相机在地面上的候选中，取水平距离离 ego 原点
    # 最近的那一解（镜像解的误差差在浮点噪声级，不能让误差主导）。
    above = [c for c in cands if c[1][2, 3] > 0.05]
    pool = above if above else cands
    best_err = min(c[0] for c in pool)
    near = [c for c in pool if c[0] <= best_err + 0.2]
    err, T_cam2ego, scan = min(
        near, key=lambda c: c[1][0, 3] ** 2 + c[1][1, 3] ** 2)
    if err > 3.0:
        print(f'[WARN] PnP 重投影误差 {err:.2f}px 偏大，请检查三个角点坐标/单位')
    else:
        print(f'[OK] PnP 重投影误差 = {err:.3f} px  '
              f'(相机高 {T_cam2ego[2,3]:.2f} m)')

    # 直观的角度报告：相机在 ego 系的位置/朝向
    pos = T_cam2ego[:3, 3]
    fwd = T_cam2ego[:3, 2]                # 相机 +z 在 ego 系的单位向量
    fwd = fwd / np.linalg.norm(fwd)
    pitch = float(np.degrees(np.arcsin(np.clip(-fwd[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
    print(f'[OK] 相机位置 ego(x,y,z)=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) m')
    print(f'[OK] 相机前向 ego=({fwd[0]:.3f},{fwd[1]:.3f},{fwd[2]:.3f})  '
          f'-> pitch(下视为正)={pitch:.2f} deg, yaw={yaw:.2f} deg')
    print('T_cam2ego:\n', np.round(T_cam2ego, 5))
    return T_cam2ego, err, pitch, yaw


# ======================================================================
# CLI
# ======================================================================
def _cmd_intrinsics(args):
    calibrate_intrinsics(args.images, nx=args.nx, ny=args.ny,
                         square_mm=args.square,
                         native=(args.native[0], args.native[1]),
                         out_npz=args.out)


def _cmd_onnx_input(args):
    data = np.load(args.npz)
    K = data['K']
    native = data['native']
    native_w, native_h = int(native[0]), int(native[1])
    print(f'[INFO] native={native_w}x{native_h} K=\n{K}')

    Kc, s, content = K_scaled_to_canvas(
        K, native_w, native_h, canvas=(CANVAS_W, CANVAS_H))
    print(f'[OK] 640x384 画布内参 K_canvas (s={s:.6f}, content={content[0]}'
          f'x{content[1]}):\n{Kc}')

    T = T_cam2ego_from_measurement(
        pitch_deg=args.pitch, roll_deg=args.roll, yaw_deg=args.yaw,
        cam_pos=(args.x, args.y, args.z))
    print('T_cam2ego:\n', T)

    img2lidar = assemble_img2lidar(Kc, T)
    print('img2lidar (4x4, float32 喂 ONNX, 形状 (1,1,4,4)):\n',
          img2lidar.astype(np.float32))
    onnx_feed = {
        'input': f'(1,3,{CANVAS_H},{CANVAS_W}) float32 = (RGB-mean)/std, '
                 f'mean={IMAGENET_MEAN}, std={IMAGENET_STD}, bgr->rgb',
        'img2lidar': img2lidar.astype(np.float32).tolist(),
        'note': 'img2lidar 目标坐标系=ego(BEV)系；外参近似来自安装角/高度，'
                '建议用 --frame 画地面网格校验后再使用',
    }
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(onnx_feed, f, indent=2)
        print(f'[OK] ONNX 输入已保存 -> {args.out}')

    if args.frame:
        frame = cv2.imread(args.frame)
        if frame is None:
            print('[WARN] 无法读取 --frame，跳过投影校验')
        else:
            vis = draw_ground_grid_overlay(frame, Kc, T)
            cv2.imwrite(args.frame + '.grid_check.jpg', vis)
            print(f'[OK] 网格校验图已保存 -> {args.frame}.grid_check.jpg '
                  f'(绿线=1m地面网格, 红点=ego原点, 红轴=+x前, 蓝轴=+y左)')
            print('     肉眼检查：绿色网格应压在真实地面/墙根线上；'
                  '若偏斜，调整 --pitch/--roll/--z 重跑。')


def _cmd_extrinsic_pnp(args):
    data = np.load(args.npz)
    K = data['K']
    dist = data['dist']
    if dist.ndim == 1:
        dist = dist.reshape(1, -1)
    native = data['native']
    native_w, native_h = int(native[0]), int(native[1])

    if args.x_corr is not None and args.y_corr is not None:
        x_corr_ego = (args.x_corr[0], args.x_corr[1])
        y_corr_ego = (args.y_corr[0], args.y_corr[1])
        sq, by = None, 0.0
    elif args.square_mm is not None:
        x_corr_ego = y_corr_ego = None
        sq, by = args.square_mm / 1000.0, args.board_yaw
    else:
        raise SystemExit('[ERROR] 请给 (--x-corr+--y-corr) 或 --square-mm')
    T, err, pitch, yaw = T_cam2ego_from_pnp(
        args.image, args.nx, args.ny, K, dist,
        origin_ego=(args.origin[0], args.origin[1]),
        x_corr_ego=x_corr_ego, y_corr_ego=y_corr_ego,
        square_m=sq, board_yaw_deg=by)

    lidar2cam = np.linalg.inv(T)
    img2lidar = assemble_img2lidar(K, T)   # K 是 640x384 的 K_canvas
    print('lidar2cam (=inv(T_cam2ego)):\n', np.round(lidar2cam, 6))
    print('img2lidar (喂 ONNX, float32, (1,1,4,4)):\n',
          img2lidar.astype(np.float32))

    feed = {
        'img2lidar': img2lidar.astype(np.float32).tolist(),
        'K_canvas_640x384': K.tolist(),
        'T_cam2ego': T.tolist(),
        'pnp_reproj_px': err,
        'note': '外参由 PnP 视觉标定解出（含 roll/pitch/yaw），'
                '非人工测量；使用前提：棋盘平铺于 ego 地面且 3 角点坐标正确。',
    }
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(feed, f, indent=2)
        print(f'[OK] ONNX 输入已保存 -> {args.out}')

    if args.frame:
        frame = cv2.imread(args.frame)
        if frame is None:
            print('[WARN] 无法读取 --frame，跳过投影校验')
        else:
            vis = draw_ground_grid_overlay(frame, K, T)
            cv2.imwrite(args.frame + '.grid_check.jpg', vis)
            print(f'[OK] 网格校验图已保存 -> {args.frame}.grid_check.jpg')
            print('     绿线=1m地面网格(应压在真实地面/瓷砖缝上)；'
                  '红点=ego原点；红轴=+x前；蓝轴=+y左')


def main():
    p = argparse.ArgumentParser(
        description='USB 相机标定 -> 生成 BEVOCC ONNX 的 img2lidar 输入')
    sub = p.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('intrinsics', help='棋盘格标内参')
    p1.add_argument('--images', required=True, help='棋盘格照片目录或单张图')
    p1.add_argument('--nx', type=int, default=9)
    p1.add_argument('--ny', type=int, default=6)
    p1.add_argument('--square', type=float, default=25.0, help='格子边长 mm')
    p1.add_argument('--native', nargs=2, type=int, default=[1920, 1080],
                    metavar=('W', 'H'), help='相机原生分辨率')
    p1.add_argument('--out', default='calib.npz')
    p1.set_defaults(func=_cmd_intrinsics)

    p2 = sub.add_parser(
        'onnx-input', help='由 calib.npz + 安装角/高度生成 img2lidar')
    p2.add_argument('--npz', required=True, help='intrinsics 输出的 npz')
    p2.add_argument('--pitch', type=float, default=0.0, help='俯仰角(deg,>0下看)')
    p2.add_argument('--roll', type=float, default=0.0, help='横滚角(deg)')
    p2.add_argument('--yaw', type=float, default=0.0, help='偏航角(deg)')
    p2.add_argument('--x', type=float, default=0.0, help='相机光心 x(ego, m)')
    p2.add_argument('--y', type=float, default=0.0, help='相机光心 y(ego, m)')
    p2.add_argument('--z', type=float, default=1.4, help='相机离地高度(ego z, m)')
    p2.add_argument('--frame', default=None,
                    help='实拍地面图(含标线)，用于投影校验')
    p2.add_argument('--out', default=None, help='保存 onnx 输入 json')
    p2.set_defaults(func=_cmd_onnx_input)

    p3 = sub.add_parser(
        'extrinsic-pnp',
        help='棋盘平放地面+卷尺量3角点 -> PnP 解含角度的6DOF外参（不依赖角度测量设备）')
    p3.add_argument('--npz', required=True, help='intrinsics 输出的 npz')
    p3.add_argument('--image', required=True,
                    help='拍到地上棋盘的图（640x384 ROI 帧，原始含畸变即可）')
    p3.add_argument('--nx', type=int, default=9)
    p3.add_argument('--ny', type=int, default=6)
    p3.add_argument('--origin', nargs=2, type=float, required=True,
                    metavar=('X', 'Y'),
                    help='内角点(row0,col0)的 ego(x,y) [m]')
    p3.add_argument('--x-corr', nargs=2, type=float, default=None,
                    metavar=('X', 'Y'),
                    help='(方式A) 内角点(row0,col1)的 ego(x,y) [m]')
    p3.add_argument('--y-corr', nargs=2, type=float, default=None,
                    metavar=('X', 'Y'),
                    help='(方式A) 内角点(row1,col0)的 ego(x,y) [m]')
    p3.add_argument('--square-mm', type=float, default=None,
                    help='(方式B) 实测每格边长 mm，如 26')
    p3.add_argument('--board-yaw', type=float, default=0.0,
                    help='(方式B) 棋盘列方向相对 ego+x 偏角(deg)，对齐=0')
    p3.add_argument('--frame', default=None,
                    help='棋盘移走后的场景图，用于地面网格校验')
    p3.add_argument('--out', default=None, help='保存 onnx 输入 json')
    p3.set_defaults(func=_cmd_extrinsic_pnp)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
