# ------------------------------------------------------------------------
# OccScanNet 3D OCC 标注检查：随机 N 帧，把语义体素按内外参投影到图像
#
# 关键定义（已实证，来自 generate_gt.py / occscannet_dataset.py / pkl）：
#   - 新网格(重生成 v2): target (64, 64, 32) = [Y, X, Z]，voxel_size=0.075 m，
#     物理范围 4.8x4.8x2.4 m，voxel_origin.z=-0.05 贴地；
#     也兼容旧网格 (60,60,36)/0.08m。网格参数从 pkl 读取。
#   - 类别 12 类：0 empty, 1 ceiling, 2 floor, 3 wall, 4 window, 5 chair,
#     6 bed, 7 sofa, 8 table, 9 tvs, 10 furn, 11 objs, 255 unknown
#   - 颜色用 ISO 官方 12 类配色（OccScanNet_vis_pred.py）
#
# 输出到 --out：
#   <scene>_<frame>_overlay.png : 语义体素中心投影到原图，逐类着色画点（近处在上）
#   <scene>_<frame>_sem2d.png   : 深度缓冲后的"体素投影 2D 语义图"（每像素最近体素）
#   legend.png                  : 12 类颜色-语义图例
#
# 用法：
#   python projects/BEVOCC/tools/visualize_occscannet_gt.py \
#       --num 50 --out work_dirs/occscannet_vis_gt_v2
# ------------------------------------------------------------------------
import argparse
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VOXEL_SIZE = 0.075  # 新网格 v2 默认（从 pkl voxel_size 读取，兼容旧 0.08）
GRID = (64, 64, 32)  # (Y, X, Z) 默认（从 pkl target 形状读取）

# ISO 官方 12 类配色（RGB，来自 OccScanNet_vis_pred.py）
# 改动：floor 与 tv 对换(floor=绿更清晰)；wall/furn/objs 原为蓝系易混淆，
#       改为 棕/青/品红 增强区分度。
CLASS_NAMES = [
    'empty', 'ceiling', 'floor', 'wall', 'window', 'chair', 'bed', 'sofa',
    'table', 'tvs', 'furn', 'objs', 'unknown'
]
ISO12_RGB = np.array([
    (255, 255, 255),  # 0  empty   (改: 白, 可通行/无障碍)
    (255, 202, 251),  # 1  ceiling
    (0, 216, 0),      # 2  floor     (改: 绿, 与 tv 对换)
    (150, 95, 60),    # 3  wall      (改: 深棕, 原浅蓝)
    (82, 42, 127),    # 4  window
    (224, 250, 30),   # 5  chair
    (255, 0, 65),     # 6  bed
    (144, 177, 144),  # 7  sofa
    (246, 110, 31),   # 8  table
    (208, 192, 122),  # 9  tv        (改: 黄, 与 floor 对换)
    (0, 180, 220),    # 10 furn     (改: 青, 原中蓝)
    (200, 40, 200),   # 11 objs     (改: 品红, 原深青)
], dtype=np.uint8)
COLOR_UNKNOWN_RGB = np.array([90, 90, 90], dtype=np.uint8)

_FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def _load_font(size):
    if os.path.exists(_FONT):
        try:
            return ImageFont.truetype(_FONT, size)
        except Exception:  # noqa: BLE001
            pass
    return ImageFont.load_default()


def draw_legend(out_path):
    """绘制 12 类 + unknown 的图例（RGB 配色）。"""
    ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255]
    colors = [tuple(int(c) for c in ISO12_RGB[i]) for i in range(12)] + \
        [tuple(int(c) for c in COLOR_UNKNOWN_RGB)]
    names = CLASS_NAMES
    n = len(names)
    n_cols = 2
    n_rows = (n + n_cols - 1) // n_cols
    sw, sh, row_h, pad, gap, tg = 76, 30, 46, 20, 48, 12
    font = _load_font(20)
    title_font = _load_font(30)
    sub_font = _load_font(16)
    texts = [f'{cid:02d}  {name}' for cid, name in zip(ids, names)]
    max_w = max(
        font.getlength(t) if hasattr(font, 'getlength') else 100 for t in texts)
    col_w = pad + sw + tg + max_w + pad
    title = 'OccScanNet 3D OCC 12-class GT'
    sub = '0 empty / 1-11 semantic / 255 unknown(not detected)'
    img_w = max(int(col_w * n_cols + gap + 2 * pad),
                int(title_font.getlength(title) + 2 * pad))
    rows_top = 16 + 38 + 8 + 22 + 16
    img_h = rows_top + n_rows * row_h + 20
    img = Image.new('RGB', (int(img_w), int(img_h)), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 16), title, fill=(20, 20, 20), font=title_font)
    draw.text((pad, 16 + 38 + 8), sub, fill=(90, 90, 90), font=sub_font)
    for idx, (cid, name, color) in enumerate(zip(ids, names, colors)):
        col = idx // n_rows
        row = idx % n_rows
        x = pad + col * (col_w + gap)
        y = rows_top + row * row_h + (row_h - sh) // 2
        draw.rectangle([x, y, x + sw, y + sh], fill=tuple(color),
                       outline=(0, 0, 0), width=1)
        draw.text((x + sw + tg, y + 2), f'{cid:02d}  {name}',
                  fill=(20, 20, 20), font=font)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    print(f'图例已保存: {out_path}')


def build_voxels(target, voxel_size=VOXEL_SIZE):
    """target (Y,X,Z) -> world 坐标体素 + label（网格参数来自 target 形状）。"""
    t = np.asarray(target)
    iy, ix, iz = np.indices(t.shape)
    world = np.stack([
        ix * voxel_size, iy * voxel_size, iz * voxel_size
    ], -1).reshape(-1, 3) + voxel_size / 2.0
    lbl = t.reshape(-1).astype(np.int64)
    return world, lbl


def project_to_pixels(world, voxel_origin, cam_pose, intrinsic, W, H):
    """world 局部坐标体素 -> 图像像素。返回 (u, v, depth, valid)。"""
    w = world + np.asarray(voxel_origin, dtype=np.float64).reshape(1, 3)
    inv = np.linalg.inv(cam_pose)
    cam = (inv[:3, :3] @ w.T + inv[:3, 3:]).T
    K = intrinsic[:3, :3]
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u = np.round(pix[:, 0]).astype(int)
    v = np.round(pix[:, 1]).astype(int)
    valid = ((u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam[:, 2] > 0))
    return u, v, cam[:, 2], valid


def make_overlay(img, u, v, depth, lbl, valid, show_unknown, radius):
    """在图像上按类着色画体素点（近处在上）。"""
    overlay = img.copy()
    idx = np.where(valid)[0]
    order = idx[np.argsort(depth[idx])]  # 近->远；从远开始画，近的覆盖
    unk_rgb = tuple(int(c) for c in COLOR_UNKNOWN_RGB)
    for j in order[::-1]:
        lb = int(lbl[j])
        if lb == 0:
            continue
        if lb == 255:
            if not show_unknown:
                continue
            color = unk_rgb
        elif 1 <= lb <= 11:
            # ISO12_RGB 数组按类别 id 索引（0=empty），lb 直接用，不要 -1
            c = ISO12_RGB[lb]
            color = (int(c[2]), int(c[1]), int(c[0]))  # RGB -> BGR
        else:
            continue
        cv2.circle(overlay, (int(u[j]), int(v[j])), radius, color, -1)
    return overlay


def make_sem2d(u, v, depth, lbl, valid, img_h, img_w):
    """深度缓冲：每像素保留最近体素的语义，得到 2D 语义图。"""
    sem = np.full((img_h, img_w), 255, dtype=np.int64)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return sem
    order = idx[np.argsort(depth[idx])]  # 近->远，取最近
    flat = v[order] * img_w + u[order]
    _, first = np.unique(flat, return_index=True)
    keep = order[first]
    sem[v[keep], u[keep]] = lbl[keep]
    return sem


def sem2color(sem):
    """标签图 -> 彩色图。ISO12_RGB 按类别 id 索引（0=empty 白），输出 BGR。"""
    out = np.full((*sem.shape, 3), 128, dtype=np.uint8)
    free = sem == 0
    out[free] = (255, 255, 255)  # empty -> 白
    valid = (sem >= 1) & (sem <= 11)
    out[valid] = ISO12_RGB[sem[valid]][:, ::-1]  # RGB -> BGR
    unk = sem == 255
    out[unk] = COLOR_UNKNOWN_RGB
    return out


def process_frame(pkl_path, posed_root, out_dir, show_unknown, radius):
    import pickle
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    scene = os.path.basename(os.path.dirname(pkl_path))
    frame = os.path.basename(pkl_path)[:-4]
    tag = f'{scene}_{frame}'

    img_path = os.path.join(posed_root, scene, frame + '.jpg')
    img = cv2.imread(img_path)
    if img is None:
        print(f'[跳过] 无图像 {img_path}')
        return None
    img_h, img_w = img.shape[:2]

    cam_pose = np.asarray(d['cam_pose'], dtype=np.float64)
    intrinsic = np.asarray(d['intrinsic'], dtype=np.float64)
    voxel_origin = np.asarray(d['voxel_origin'], dtype=np.float64)
    target = d['target_1_4']
    voxel_size = float(d.get('voxel_size', VOXEL_SIZE))

    world, lbl = build_voxels(target, voxel_size)
    u, v, depth, valid = project_to_pixels(world, voxel_origin, cam_pose,
                                           intrinsic, img_w, img_h)

    # 类别统计
    from collections import Counter
    cnt = Counter(lbl[valid].tolist())

    # 叠加图
    overlay = make_overlay(img, u, v, depth, lbl, valid, show_unknown, radius)
    p1 = os.path.join(out_dir, tag + '_overlay.png')
    cv2.imwrite(p1, overlay)

    # 2D 语义图
    sem = make_sem2d(u, v, depth, lbl, valid, img_h, img_w)
    p2 = os.path.join(out_dir, tag + '_sem2d.png')
    cv2.imwrite(p2, sem2color(sem))

    print(f'{tag}: 有效投影体素={valid.sum()}, 类别分布={dict(cnt)}')
    print(f'  -> {os.path.basename(p1)}, {os.path.basename(p2)}')
    return tag


def main():
    ap = argparse.ArgumentParser(description='OccScanNet 3D OCC 标注检查')
    ap.add_argument('--data-root', default='data/OccScanNet',
                    help='pkl 所在根目录')
    ap.add_argument('--pkl-dir', default='gathered_v2',
                    help='读取的 pkl 子目录（gathered_v2=新网格, '
                         'gathered_data=旧网格）')
    ap.add_argument('--posed-images', default='data/OccScanNet/posed_images')
    ap.add_argument('--out', default='work_dirs/occscannet_vis_gt')
    ap.add_argument('--num', type=int, default=50, help='随机可视化帧数')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--radius', type=int, default=3, help='体素点半径(像素)')
    ap.add_argument('--show-unknown', action='store_true',
                    help='是否用灰点画出 255 unknown 体素')
    args = ap.parse_args()

    gathered = os.path.join(args.data_root, args.pkl_dir)
    os.makedirs(args.out, exist_ok=True)

    draw_legend(os.path.join(args.out, 'legend.png'))

    pkls = []
    for scene in sorted(os.listdir(gathered)):
        for f in sorted(os.listdir(os.path.join(gathered, scene))):
            if f.endswith('.pkl'):
                pkls.append(os.path.join(gathered, scene, f))
    print(f'[{args.pkl_dir}] 总 pkl 数: {len(pkls)}，随机取 {args.num} 帧 '
          f'(seed={args.seed})')
    rng = random.Random(args.seed)
    chosen = rng.sample(pkls, min(args.num, len(pkls)))

    done = 0
    for p in chosen:
        if process_frame(p, args.posed_images, args.out, args.show_unknown,
                         args.radius) is not None:
            done += 1
    print(f'\n完成 {done} 帧，输出目录: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
