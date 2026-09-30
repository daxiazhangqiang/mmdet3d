# ------------------------------------------------------------------------
# OccScanNet 单帧可视化脚本
#
# 读取 gathered_data 里的一帧 pkl，输出到 --out（直接存放，不建子目录）：
#   <scene>_<frame>.jpg           : 拷贝的原始单目 RGB 图像
#   <scene>_<frame>_depth.png     : 拷贝的深度图
#   <scene>_<frame>_bevocc.png    : 从 3D OCC 投影的 BEV 2D OCC 真值（俯视图，逐类着色）
#   <scene>_<frame>_seg.png       : 从 3D OCC 投影的图像语义分割图
#   <scene>_<frame>_3docc.png     : 原始 3D OCC 语义体素叠加到原图（逐类着色画点）
#   <scene>_<frame>_bevocc_overlay.png : BEV 2D OCC 有效格叠加到原图（逐类着色画点）
#
# 用法：
#   python projects/BEVOCC/tools/visualize_occscannet_frame.py \
#       --pkl data/OccScanNet/gathered_data/scene0666_01/00005.pkl \
#       --img-root data/OccScanNet/posed_images \
#       --out work_dirs/bevocc_vis
#
# target_1_4 轴序（实证）：[Y, X, Z]，Z=高度(垂直，floor 贴底)，Y/X=水平面 4.8m。
# BEV = 沿 Z 塌缩 -> (Y,X)=(60,60) 俯视图，再旋转到“相机前方朝上”。
# 类别：0=空闲(黑)，1~20=ScanNet 类(官方配色)，255=未知/忽略(深灰)。
# ------------------------------------------------------------------------
import argparse
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ScanNet 20 类官方配色（class id 1~20）
SCANNET20_COLORS = np.array([
    (174, 199, 232), (0, 255, 90), (31, 119, 180), (255, 187, 120),
    (255, 255, 0), (140, 86, 75), (255, 152, 150), (214, 39, 40),
    (197, 176, 213), (148, 103, 189), (196, 156, 148), (23, 190, 207),
    (247, 182, 210), (219, 219, 141), (255, 127, 14), (158, 218, 229),
    (44, 160, 44), (255, 255, 255), (227, 119, 194), (82, 84, 163),
], dtype=np.uint8)  # wall floor(亮绿) cabinet bed chair(亮黄) sofa table door window bookshelf
#  picture counter desk curtain refrig shower toilet sink(改白) bathtub otherfurn
SCANNET20_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub',
    'otherfurniture'
]

COLOR_FREE = np.array([20, 20, 20], dtype=np.uint8)       # 0 空闲/空
COLOR_UNKNOWN = np.array([90, 90, 90], dtype=np.uint8)    # 255 未知/忽略
COLOR_OTHER = np.array([255, 0, 255], dtype=np.uint8)     # 其它


def label2color(labels):
    """把标签图 (H, W) 映射为彩色图 (H, W, 3)。"""
    labels = np.asarray(labels, dtype=np.int64)
    out = np.zeros(labels.shape + (3,), dtype=np.uint8)
    free = labels == 0
    unk = labels == 255
    valid = (labels >= 1) & (labels <= 20)
    out[free] = COLOR_FREE
    out[unk] = COLOR_UNKNOWN
    out[valid] = SCANNET20_COLORS[labels[valid] - 1]
    out[(~free) & (~unk) & (~valid)] = COLOR_OTHER
    return out


def project_bev(voxels_xyz_label, n_y=60, n_x=60):
    """沿高度轴(dim2=Z)塌缩为 (Y, X) 俯视 BEV 2D OCC。

    实证：target_1_4 轴序 = [Y, X, Z]，Z=高度（label=2 floor 贴 Z 轴底部
    index 1~3），Y/X=水平面 4.8m。因此俯视 BEV = 沿 Z 塌缩 -> (Y, X)。

    voxels_xyz_label: (n_vox, 4) = [Y, X, Z, label]。
    每柱 (Y,X)：优先取"非空非未知"的主导语义类；无则看是否有 0(空闲)；
    全 255 则记 255。
    """
    t = voxels_xyz_label.reshape(60, 60, 36)  # [Y, X, Z]
    bev = np.full((n_y, n_x), 255, dtype=np.int64)
    for iy in range(n_y):
        for ix in range(n_x):
            col = t[iy, ix, :]  # 沿 Z(高度)
            sem = col[(col > 0) & (col < 255)]
            if sem.size > 0:
                bev[iy, ix] = np.bincount(sem.astype(int)).argmax()
            elif (col == 0).any():
                bev[iy, ix] = 0
    return bev  # (Y, X)


def _rotate_forward(bev_img, cam_pose):
    """把 (Y,X) 俯视 BEV 旋转到"相机前方朝上"。

    网格坐标：row=Y=world_y, col=X=world_x。相机前向(世界)=cam_pose[:3,2]
    投影到 (col,row)=(f_x, f_y)。要使其指向图像上方(0,-1)：
      R(θ)·(f_x,f_y)=(0,-1)，解得 θ = atan2(f_x,f_y) + 180°（+180 才能朝上）。
    这样 BEV 顶部=图像中央(相机直视方向)，便于与原图对应。
    """
    import cv2
    f = np.asarray(cam_pose, dtype=np.float64)[:3, 2]
    f_x, f_y = f[0], f[1]
    ang = np.degrees(np.arctan2(f_x, f_y)) + 180.0
    h, w = bev_img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    rot = cv2.warpAffine(
        bev_img, M, (w, h), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return rot


def project_image(voxels_xyz_label, cam_pose, intrinsic, img_h, img_w,
                  voxel_origin=None):
    """把体素中心投到像素，深度近者优先，得到图像语义标签图 (img_h, img_w)。

    voxels_xyz_label: (60,60,36) = [Y, X, Z] 3D OCC 标签。
    voxel_origin: 体素网格世界原点（局部坐标 + origin = 世界坐标，必须加）。
    """
    t = voxels_xyz_label.reshape(60, 60, 36)
    vox_unit = 0.08
    xs = np.arange(60) * vox_unit + vox_unit / 2
    ys = np.arange(60) * vox_unit + vox_unit / 2
    zs = np.arange(36) * vox_unit + vox_unit / 2
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    world = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    if voxel_origin is not None:
        world = world + np.asarray(voxel_origin, dtype=np.float64).reshape(1, 3)
    lbl = t.reshape(-1)
    ext_inv = np.linalg.inv(cam_pose)
    cam = (ext_inv[:3, :3] @ world.T + ext_inv[:3, 3:]).T
    K = intrinsic[:3, :3]
    pix = (K @ cam.T).T
    pix = pix / pix[:, -1:]
    u = pix[:, 0].astype(int)
    v = pix[:, 1].astype(int)
    valid = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h) & (cam[:, 2] > 0)

    seg = np.full((img_h, img_w), 255, dtype=np.int64)
    idxs = np.where(valid)[0]
    if len(idxs) == 0:
        return seg
    # 近->远排序，去重 (v,u) 保留最近体素
    order = idxs[np.argsort(cam[idxs, 2])]
    flat = v[order] * img_w + u[order]
    _, first = np.unique(flat, return_index=True)
    first = np.sort(first)
    keep = order[first]
    seg[v[keep], u[keep]] = lbl[keep]
    return seg


def _make_projector(cam_pose, intrinsic):
    """返回 world(3,) -> 图像像素 (u,v) 或 None 的投影函数。"""
    inv = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64))
    R = inv[:3, :3]
    T = inv[:3, 3]
    K = np.asarray(intrinsic, dtype=np.float64)[:3, :3]

    def project(w, img_w, img_h):
        c = R @ np.asarray(w, dtype=np.float64) + T
        if c[2] <= 0:
            return None
        p = K @ c
        p = p / p[2]
        u, v = int(p[0]), int(p[1])
        if 0 <= u < img_w and 0 <= v < img_h:
            return u, v
        return None

    return project


def _to_uint8(img):
    base = np.asarray(img)
    if base.dtype != np.uint8:
        base = (base * 255).astype(np.uint8)
    return base.copy()


def overlay_voxels_on_image(img, voxels_xyz_label, cam_pose, intrinsic,
                            voxel_origin, point_radius=4):
    """把原始 3D OCC 语义体素(label 1~20)中心投影到原图，逐类着色画点。

    Args:
        img: (H,W,3) RGB（0-255 uint8 或 0-1 float）。
        point_radius: 画点半径（像素）。
    Returns:
        overlay: (H,W,3) uint8 RGB。
    """
    import cv2
    overlay = _to_uint8(img)
    H, W = overlay.shape[:2]
    project = _make_projector(cam_pose, intrinsic)
    t = np.asarray(voxels_xyz_label).reshape(60, 60, 36)  # [Y, X, Z]
    ox = np.asarray(voxel_origin, dtype=np.float64)
    vu = 0.08
    cnt = 0
    for iy in range(60):
        for ix in range(60):
            for iz in range(36):
                lb = int(t[iy, ix, iz])
                if lb < 1 or lb > 20:
                    continue
                w = np.array([ox[0] + ix * vu + vu / 2,
                              ox[1] + iy * vu + vu / 2,
                              ox[2] + iz * vu + vu / 2])
                pt = project(w, W, H)
                if pt is None:
                    continue
                color = tuple(int(c) for c in SCANNET20_COLORS[lb - 1])
                cv2.circle(overlay, pt, point_radius, color, -1)
                cnt += 1
    print(f'  叠加 3D OCC 语义体素 {cnt} 个')
    return overlay


def overlay_bev_on_image(img, voxels_xyz_label, cam_pose, intrinsic,
                         voxel_origin, point_radius=4):
    """把 BEV 2D OCC 每个有效格投影到原图，按 BEV 标签着色画点。

    每个 BEV 格取"主导语义标签体素"的中心 3D 点投影到图像。
    """
    import cv2
    overlay = _to_uint8(img)
    H, W = overlay.shape[:2]
    project = _make_projector(cam_pose, intrinsic)
    t = np.asarray(voxels_xyz_label).reshape(60, 60, 36)  # [Y, X, Z]
    ox = np.asarray(voxel_origin, dtype=np.float64)
    vu = 0.08
    bev = project_bev(t)
    cnt = 0
    for iy in range(60):
        for ix in range(60):
            lb = int(bev[iy, ix])
            if lb == 255:
                continue
            col = t[iy, ix, :]
            sem = col[(col > 0) & (col < 255)]
            if sem.size > 0:
                dom = int(np.bincount(sem.astype(int)).argmax())
                zz = int(np.where(col == dom)[0][0])
            elif (col == 0).any():
                dom, zz = 0, int(np.where(col == 0)[0][0])
            else:
                continue
            w = np.array([ox[0] + ix * vu + vu / 2,
                          ox[1] + iy * vu + vu / 2,
                          ox[2] + zz * vu + vu / 2])
            pt = project(w, W, H)
            if pt is None:
                continue
            if dom == 0:
                color = tuple(int(c) for c in COLOR_FREE)
            else:
                color = tuple(int(c) for c in SCANNET20_COLORS[dom - 1])
            cv2.circle(overlay, pt, point_radius, color, -1)
            cnt += 1
    print(f'  叠加 BEV 2D OCC 格 {cnt} 个')
    return overlay


def resolve_image_path(pkl_path, img_root, img_override=None, use_png=False):
    if img_override:
        return img_override
    scene = os.path.basename(os.path.dirname(pkl_path))
    frame = os.path.basename(pkl_path)[:-4]
    exts = ('.png', '.jpg') if use_png else ('.jpg', '.png')
    for ext in exts:
        p = os.path.join(img_root, scene, frame + ext)
        if os.path.exists(p):
            return p
    return os.path.join(img_root, scene,
                        frame + ('.png' if use_png else '.jpg'))


def _add_legend(fig):
    """给 fig 添加 ScanNet 20 类图例。"""
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255)
        for c in SCANNET20_COLORS
    ]
    fig.legend(handles,
               SCANNET20_NAMES,
               loc='lower center',
               ncol=10,
               fontsize=7,
               frameon=False)


def main():
    ap = argparse.ArgumentParser(description='OccScanNet 单帧可视化')
    ap.add_argument('--pkl', required=True, help='gathered_data 单帧 pkl 路径')
    ap.add_argument('--img-root',
                    default='data/OccScanNet/posed_images',
                    help='解压后的 posed_images 根目录（含 scene 子目录）')
    ap.add_argument('--img', default=None, help='显式指定图像路径（可选）')
    ap.add_argument('--out', default='work_dirs/bevocc_vis', help='输出目录')
    ap.add_argument('--point-radius',
                    type=int,
                    default=4,
                    help='叠加到原图的画点半径(像素)，默认 4')
    ap.add_argument('--show', action='store_true', help='是否 plt.show')
    args = ap.parse_args()

    with open(args.pkl, 'rb') as f:
        d = pickle.load(f)

    img_path = resolve_image_path(args.pkl, args.img_root, args.img)
    img = plt.imread(img_path)
    img_h, img_w = img.shape[:2]
    print(f'图像: {img_path} ({img_w}x{img_h})')

    vox = d['target_1_4']  # (60, 60, 36) = [Y, X, Z]，Z=高度(垂直)
    cam_pose = np.asarray(d['cam_pose'])
    intrinsic = np.asarray(d['intrinsic'])

    # ---- 拷贝原图 + 深度图到输出目录（不建子目录） ----
    import shutil
    os.makedirs(args.out, exist_ok=True)
    scene = os.path.basename(os.path.dirname(args.pkl))
    frame = os.path.basename(args.pkl)[:-4]
    name = f'{scene}_{frame}'
    shutil.copy(img_path, os.path.join(args.out, name + '.jpg'))
    print('已拷贝原图:', os.path.join(args.out, name + '.jpg'))
    depth_path = resolve_image_path(args.pkl, args.img_root, args.img,
                                    use_png=True)
    if os.path.exists(depth_path):
        shutil.copy(depth_path, os.path.join(args.out, name + '_depth.png'))
        print('已拷贝深度图:', os.path.join(args.out, name + '_depth.png'))
    else:
        print('警告: 未找到深度图', depth_path)

    # ---- BEV 2D OCC GT：沿高度(dim2)塌缩 -> (Y,X)=(60,60) 俯视图，前方朝上 ----
    bev = project_bev(vox)
    bev_img = _rotate_forward(label2color(bev), cam_pose)

    # ---- 图像稠密语义分割 GT ----
    seg = project_image(vox, cam_pose, intrinsic, img_h, img_w,
                        d['voxel_origin'])
    seg_img = label2color(seg)

    # ---- 图 1：BEV 2D OCC 真值 ----
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.imshow(bev_img, interpolation='nearest')
    ax1.set_title(f'BEV 2D OCC GT (Y,X)={bev.shape} (rotated: forward=up)')
    ax1.axis('off')
    _add_legend(fig1)
    p1 = os.path.join(args.out, name + '_bevocc.png')
    fig1.tight_layout(rect=[0, 0.06, 1, 1])
    fig1.savefig(p1, dpi=110, bbox_inches='tight')
    plt.close(fig1)

    # ---- 图 2：图像稠密语义分割真值 ----
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.imshow(seg_img, interpolation='nearest')
    ax2.set_title('Image semantic seg GT (from 3D OCC, 近处优先)')
    ax2.axis('off')
    _add_legend(fig2)
    p2 = os.path.join(args.out, name + '_seg.png')
    fig2.tight_layout(rect=[0, 0.06, 1, 1])
    fig2.savefig(p2, dpi=110, bbox_inches='tight')
    plt.close(fig2)

    print('已保存:', p1)
    print('已保存:', p2)

    # ---- 叠加：原始 3D OCC 语义体素 投影到原图（_3docc） ----
    ov1 = overlay_voxels_on_image(img, vox, cam_pose, intrinsic,
                                  d['voxel_origin'], args.point_radius)
    p3 = os.path.join(args.out, name + '_3docc.png')
    plt.imsave(p3, ov1)
    print('已保存:', p3)

    # ---- 叠加：BEV 2D OCC 有效格 投影到原图（_bevocc_overlay） ----
    ov2 = overlay_bev_on_image(img, vox, cam_pose, intrinsic,
                               d['voxel_origin'], args.point_radius)
    p4 = os.path.join(args.out, name + '_bevocc_overlay.png')
    plt.imsave(p4, ov2)
    print('已保存:', p4)

    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
