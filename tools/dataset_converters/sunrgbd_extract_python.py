"""纯 Python 复刻 data/sunrgbd/matlab 的三个提取脚本（无需 MATLAB/Octave）。

对应关系:
  extract_split.m           -> 生成 sunrgbd_trainval/{train,val}_data_idx.txt
  extract_rgbd_data_v2.m    -> 生成 sunrgbd_trainval/{depth,image,calib,label}/*
  extract_rgbd_data_v1.m    -> 生成 sunrgbd_trainval/label_v1/*

用法::

    python tools/dataset_converters/sunrgbd_extract_python.py \
        --official-dir data/sunrgbd/OFFICIAL_SUNRGBD \
        --trainval-dir data/sunrgbd/sunrgbd_trainval \
        --workers 8

要点:
  - depth 解码: depthInpaint = bitor(depth>>3, depth<<13)  (uint16, 模 2^16), /1000, 截断 8m。
  - 点云反投影: x3=(x-cx)*d/fx, y3=(y-cy)*d/fy, z3=d; 点=[x3, z3, -y3]; 再乘 Rtilt。
  - 点云颜色为 RGB（读图后转 RGB），范围 [0,1]。
  - calib: 第 1 行 Rtilt 9 个数(列主序), 第 2 行 K 9 个数(列主序)。
  - depth/*.mat: scipy savemat, 键名 instance, float32 Nx6 = [x,y,z,r,g,b]。
  - 全程 float32，与 mmdet3d LoadPointsFromFile 读取 (dtype=float32) 一致。
"""

import argparse
import os
from concurrent import futures as futures
from shutil import copyfile

import cv2
import numpy as np
from scipy import io as sio

STRIP_LEN = 16  # 路径前缀 '/n/fs/sun3d/data' 的长度


def load_struct(path):
    return sio.loadmat(path, struct_as_record=False)


def s(ndarr):
    """把 <U... 数组/标量转成普通 str。"""
    a = np.asarray(ndarr)
    if a.ndim == 0:
        return str(a.item())
    return str(a.reshape(-1)[0])


def decode_depth(depth_vis):
    """uint16 深度 -> float32 米，并截断 8m。"""
    depth_vis = depth_vis.astype(np.uint16)
    depth_inpaint = np.bitwise_or(
        np.right_shift(depth_vis, 3), np.left_shift(depth_vis, 13))
    depth_inpaint = depth_inpaint.astype(np.float32) / 1000.0
    depth_inpaint[depth_inpaint > 8] = 8
    return depth_inpaint


def read_3d_pts_general(depth_inpaint, K, rgb_path):
    """复刻 SUNRGBDtoolbox/readData/read_3d_pts_general.m。"""
    H, W = depth_inpaint.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    im = cv2.imread(rgb_path)
    if im is None:
        raise FileNotFoundError(f'无法读取图像: {rgb_path}')
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # meshgrid(1:W, 1:H) —— 注意 x 随列变化
    x = np.tile(np.arange(1, W + 1, dtype=np.float32), (H, 1))
    y = np.tile(np.arange(1, H + 1, dtype=np.float32), (W, 1)).T
    x3 = (x - cx) * depth_inpaint / fx
    y3 = (y - cy) * depth_inpaint / fy
    z3 = depth_inpaint

    points3d = np.stack([x3, z3, -y3], axis=-1).reshape(-1, 3)
    invalid = depth_inpaint.reshape(-1) == 0
    points3d[invalid] = np.nan
    return points3d, rgb.reshape(-1, 3)


def read3d_points(depth_path, rgb_path, K, Rtilt):
    """复刻 SUNRGBDtoolbox/readData/read3dPoints.m。"""
    depth_vis = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_vis is None:
        raise FileNotFoundError(f'无法读取深度: {depth_path}')
    depth_inpaint = decode_depth(depth_vis)
    points3d, rgb = read_3d_pts_general(depth_inpaint, K, rgb_path)
    points3d = (Rtilt @ points3d.T).T
    return points3d, rgb


def write_calib(filepath, K, Rtilt):
    """第 1 行 Rtilt 列主序 9 个数, 第 2 行 K 列主序 9 个数。"""
    rt_line = ' '.join('%.8f' % v for v in Rtilt.T.ravel())
    k_line = ' '.join('%.8f' % v for v in K.T.ravel())
    with open(filepath, 'w') as f:
        f.write(rt_line + '\n' + k_line + '\n')


def write_label(filepath, g3d_struct, g2d_struct):
    """label 格式: classname xmin ymin w h cx cy cz sx sy sz ox oy。"""
    n = g3d_struct.shape[1]
    lines = []
    for j in range(n):
        g3d = g3d_struct[0, j]
        g2d = g2d_struct[0, j]
        classname = s(g3d.classname)
        box2d = np.asarray(g2d.gtBb2D).reshape(-1).astype(int)
        centroid = np.asarray(g3d.centroid).reshape(-1)
        coeffs = np.abs(np.asarray(g3d.coeffs).reshape(-1))
        orientation = np.asarray(g3d.orientation).reshape(-1)
        lines.append(
            '%s %d %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f' %
            (classname, box2d[0], box2d[1], box2d[2], box2d[3], centroid[0],
             centroid[1], centroid[2], coeffs[0], coeffs[1], coeffs[2],
             orientation[0], orientation[1]))
    if lines:
        with open(filepath, 'w') as f:
            f.write('\n'.join(lines) + '\n')
    else:
        # 无对象时写空文件（不能写单个换行，否则 SUNRGBDInstance 解析会崩）
        open(filepath, 'w').close()


def extract_split(official_dir, trainval_dir):
    """复刻 extract_split.m: 写 train/val 索引。"""
    sp = load_struct(
        os.path.join(official_dir, 'SUNRGBDtoolbox', 'SUNRGBDtoolbox',
                     'traintestSUNRGBD', 'allsplit.mat'))
    alltrain = np.asarray(sp['alltrain']).reshape(-1)
    alltest = np.asarray(sp['alltest']).reshape(-1)
    train_keys = {os.path.normpath(s(p)[STRIP_LEN:]) for p in alltrain}
    val_keys = {os.path.normpath(s(p)[STRIP_LEN:]) for p in alltest}
    print(f'allsplit: train={len(train_keys)} val={len(val_keys)}')

    meta = load_struct(
        os.path.join(official_dir, 'SUNRGBDMeta3DBB_v2.mat'))['SUNRGBDMeta']
    os.makedirs(trainval_dir, exist_ok=True)
    train_f = open(os.path.join(trainval_dir, 'train_data_idx.txt'), 'w')
    val_f = open(os.path.join(trainval_dir, 'val_data_idx.txt'), 'w')
    n_train = n_val = n_unmapped = 0
    for i in range(meta.shape[1]):
        dp = s(meta[0, i].depthpath)[STRIP_LEN:]
        folder = os.path.normpath(os.path.dirname(os.path.dirname(dp)))
        if folder in train_keys:
            train_f.write(f'{i + 1}\n')
            n_train += 1
        elif folder in val_keys:
            val_f.write(f'{i + 1}\n')
            n_val += 1
        else:
            n_unmapped += 1
    train_f.close()
    val_f.close()
    print(f'extract_split: train={n_train} val={n_val} unmapped={n_unmapped}')
    return n_train, n_val


def process_v2_sample(args):
    image_id, meta3, meta2, official_dir, trainval_dir = args
    data = meta3[0, image_id]
    dp = os.path.join(official_dir, s(data.depthpath)[STRIP_LEN:].lstrip('/'))
    rp = os.path.join(official_dir, s(data.rgbpath)[STRIP_LEN:].lstrip('/'))
    idx = image_id + 1
    out_depth = os.path.join(trainval_dir, 'depth', f'{idx:06d}.mat')
    out_image = os.path.join(trainval_dir, 'image', f'{idx:06d}.jpg')
    out_calib = os.path.join(trainval_dir, 'calib', f'{idx:06d}.txt')
    out_label = os.path.join(trainval_dir, 'label', f'{idx:06d}.txt')

    try:
        points3d, rgb = read3d_points(dp, rp, data.K, data.Rtilt)
        keep = ~np.isnan(points3d[:, 0])
        points3d = points3d[keep]
        rgb = rgb[keep]
        points3d_rgb = np.concatenate([points3d, rgb],
                                      axis=1).astype(np.float32)
        sio.savemat(out_depth, {'instance': points3d_rgb})
        copyfile(rp, out_image)
        write_calib(out_calib, data.K, data.Rtilt)
        data2d = meta2[0, image_id]
        write_label(out_label, data.groundtruth3DBB, data2d.groundtruth2DBB)
        return idx, True, ''
    except Exception as e:  # noqa: BLE001
        return idx, False, f'{type(e).__name__}: {e}'


def extract_v2(official_dir, trainval_dir, workers=8):
    """复刻 extract_rgbd_data_v2.m。"""
    for d in ('depth', 'image', 'calib', 'label', 'seg_label'):
        os.makedirs(os.path.join(trainval_dir, d), exist_ok=True)
    meta3 = load_struct(
        os.path.join(official_dir, 'SUNRGBDMeta3DBB_v2.mat'))['SUNRGBDMeta']
    meta2 = load_struct(
        os.path.join(official_dir, 'SUNRGBDMeta2DBB_v2.mat'))['SUNRGBDMeta2DBB']

    tasks = [(i, meta3, meta2, official_dir, trainval_dir)
             for i in range(meta3.shape[1])]
    ok = fail = 0
    with futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, success, err in ex.map(process_v2_sample, tasks, chunksize=16):
            if success:
                ok += 1
            else:
                fail += 1
                print(f'  [{idx}] 失败: {err}')
            if (idx % 1000) == 0:
                print(f'  ... {idx}/{meta3.shape[1]} ok={ok} fail={fail}')
    print(f'extract_v2: ok={ok} fail={fail} / {meta3.shape[1]}')


def extract_v1(official_dir, trainval_dir, workers=8):
    """复刻 extract_rgbd_data_v1.m: 写 label_v1。逐样本容错。"""
    label_dir = os.path.join(trainval_dir, 'label_v1')
    os.makedirs(label_dir, exist_ok=True)
    meta = load_struct(
        os.path.join(official_dir, 'SUNRGBDtoolbox', 'SUNRGBDtoolbox',
                     'Metadata', 'SUNRGBDMeta.mat'))['SUNRGBDMeta']

    def process(i):
        data = meta[0, i]
        out = os.path.join(label_dir, f'{i + 1:06d}.txt')
        try:
            write_label(out, data.groundtruth3DBB, data.groundtruth2DBB)
            return i + 1, True, ''
        except Exception as e:  # noqa: BLE001
            # 3DBB/2DBB 数量不匹配时写空文件，保持目录完整
            with open(out, 'w'):
                pass
            return i + 1, False, f'{type(e).__name__}: {e}'

    ok = fail = 0
    with futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, success, err in ex.map(process, range(meta.shape[1]),
                                        chunksize=32):
            if success:
                ok += 1
            else:
                fail += 1
    print(f'extract_v1: ok={ok} fail={fail} / {meta.shape[1]}')


def backfill_empty_labels(trainval_dir):
    """为 label/ 目录中缺失的样本写空 label 文件（mmdet3d 读取需要）。"""
    label_dir = os.path.join(trainval_dir, 'label')
    have = {f.split('.')[0] for f in os.listdir(label_dir)}
    n = 0
    for i in range(1, 10336):
        if f'{i:06d}' not in have:
            with open(os.path.join(label_dir, f'{i:06d}.txt'), 'w'):
                pass
            n += 1
    print(f'backfill_empty_labels: 补写空 label {n} 个')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--official-dir',
                    default='data/sunrgbd/OFFICIAL_SUNRGBD')
    ap.add_argument('--trainval-dir',
                    default='data/sunrgbd/sunrgbd_trainval')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--skip-split', action='store_true')
    ap.add_argument('--skip-v1', action='store_true')
    args = ap.parse_args()

    if not args.skip_split:
        extract_split(args.official_dir, args.trainval_dir)
    extract_v2(args.official_dir, args.trainval_dir, args.workers)
    if not args.skip_v1:
        extract_v1(args.official_dir, args.trainval_dir, args.workers)
    print('全部提取完成！')


if __name__ == '__main__':
    main()
