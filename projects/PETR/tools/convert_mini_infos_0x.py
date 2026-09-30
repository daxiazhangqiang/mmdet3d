#!/usr/bin/env python
# ------------------------------------------------------------------------
# 把 mmdetection3d 1.x 格式的 nuScenes infos（data_list）转换成
# 旧 0.x PETR 格式的 pkl（infos + cams/gt_boxes...），供
# projects/PETR/petr/datasets.py 的 CustomNuScenesDataset 读取。
#
# 用于在 mmdetection3d 里用本机数据验证 PETR 训练链路。
# 用法：
#   python projects/PETR/tools/convert_mini_infos_0x.py \
#       --data-root data/nuscenes --split train --out petr0x_infos_train.pkl
# ------------------------------------------------------------------------
import argparse
import os.path as osp
import pickle

import numpy as np

CAM_NAMES = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK',
    'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]


def convert_info(info, data_root):
    """1.x data_list item -> 0.x info dict."""
    # lidar（存相对路径，由数据集按 data_root 拼接）
    lidar_path = info['lidar_points']['lidar_path']
    # camera
    cams = {}
    for cam in CAM_NAMES:
        cam_info = info['images'][cam]
        # 1.x lidar2cam 4x4
        lidar2cam = np.asarray(cam_info['lidar2cam'], dtype=np.float64)
        R = lidar2cam[:3, :3]  # lidar -> cam 旋转
        t = lidar2cam[:3, 3]  # lidar -> cam 平移
        # 反推 0.x 字段，使 CustomNuScenesDataset 算出的 lidar2cam_rt 与 1.x 一致：
        #   R0 = R,  t0 = -(R @ t)
        cams[cam] = dict(
            data_path=cam_info['img_path'],
            timestamp=int(cam_info['timestamp'] * 1e6),
            sensor2lidar_rotation=R,
            sensor2lidar_translation=-(R @ t),
            cam_intrinsic=np.asarray(
                cam_info['cam2img'], dtype=np.float64)[:3, :3],
        )
    # annotations
    instances = info.get('instances', [])
    gt_boxes = np.array([inst['bbox_3d'] for inst in instances],
                        dtype=np.float32).reshape(-1, 7)
    gt_velocity = np.array([inst['velocity'] for inst in instances],
                           dtype=np.float32).reshape(-1, 2)
    num_lidar_pts = np.array([inst['num_lidar_pts'] for inst in instances],
                             dtype=np.int64)
    num_radar_pts = np.array([inst['num_radar_pts'] for inst in instances],
                             dtype=np.int64)
    valid_flag = np.array([inst['bbox_3d_isvalid'] for inst in instances],
                          dtype=bool)
    return dict(
        token=info['token'],
        lidar_path=lidar_path,
        sweeps=[],  # 检测冒烟测试不需要多扫帧
        cams=cams,
        timestamp=int(info['timestamp'] * 1e6),
        gt_boxes=gt_boxes,
        gt_names=np.array([], dtype=object),
        gt_velocity=gt_velocity,
        num_lidar_pts=num_lidar_pts,
        num_radar_pts=num_radar_pts,
        valid_flag=valid_flag,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='data/nuscenes')
    parser.add_argument('--split', default='train', choices=['train', 'val'])
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    in_pkl = osp.join(args.data_root, f'nuscenes_infos_{args.split}.pkl')
    data = pickle.load(open(in_pkl, 'rb'))
    data_list = data['data_list']
    metainfo = data.get('metainfo', {})
    categories = metainfo.get('categories', {})
    # label -> name（按 metainfo categories 的值排序）
    class_names = [None] * (max(categories.values()) + 1)
    for name, idx in categories.items():
        class_names[idx] = name
    print(f'[INFO] {args.split}: {len(data_list)} samples, '
          f'{len(class_names)} classes')

    infos = [convert_info(info, args.data_root) for info in data_list]
    # 填 gt_names（0.x 用类别名）
    for info in infos:
        pass
    # 用 convert_info 里未填的 gt_names 补全
    for i, raw in enumerate(data_list):
        insts = raw.get('instances', [])
        infos[i]['gt_names'] = np.array(
            [class_names[inst['bbox_label']] for inst in insts], dtype=object)

    out = args.out or osp.join(args.data_root,
                               f'petr0x_infos_{args.split}.pkl')
    pickle.dump({'infos': infos, 'metadata': metainfo}, open(out, 'wb'))
    print(f'[OK] saved: {out}')
    # 数值校验：重建 lidar2cam 与 1.x 对比
    if infos:
        c = infos[0]['cams']['CAM_FRONT']
        R0, t0 = c['sensor2lidar_rotation'], c['sensor2lidar_translation']
        lidar2cam_r = np.linalg.inv(R0)
        lidar2cam_rt = np.eye(4)
        lidar2cam_rt[:3, :3] = lidar2cam_r.T
        lidar2cam_rt[3, :3] = -t0 @ lidar2cam_r.T
        ref = np.asarray(data_list[0]['images']['CAM_FRONT']['lidar2cam'])
        print(f'[CHECK] lidar2cam 重建 max_diff = '
              f'{np.abs(lidar2cam_rt - ref).max():.2e}')


if __name__ == '__main__':
    main()
