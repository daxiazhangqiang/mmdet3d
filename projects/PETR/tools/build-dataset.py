#!/usr/bin/env python
# -------------------------------------------------------------------------
# mmdetection3d/projects/PETR/tools/build-dataset.py
#
# 生成 PETR BEVSeg（车道线/HDmaps）训练所需的地图数据：
#   - 遍历 nuScenes 原始数据，为每个关键帧计算 3 通道 BEV 地图掩码
#     （dri=drivable_area, lan=lane_divider|road_divider, vie=车辆二值图），
#     以 npz 形式存到 <dataroot>/<info_prefix>/ 下；
#   - 生成 <info_prefix>_infos_{train,val}.pkl（含 maps.map_mask 路径 +
#     完整 0.x 检测 info：cams/lidar_path/sweeps/gt_boxes/gt_names/gt_velocity）。
#
# 已适配 mmdet3d 1.x / mmcv 2.x / mmengine（由旧版 mmcv1+mmdet3d0.x 移植）：
#   - mmcv.dump/load/track_iter_progress/check_file_exist → mmengine 等价物
#   - mmdet3d.core.* → mmdet3d.structures.bbox_3d.utils
#   - NuScenesDataset.NameMapping → 本地 NUSCENES_NAME_MAPPING
#   - map_api.py → 直接用 nuscenes-devkit 的 NuScenesMap
#
# 用法（云服务器全量数据，默认）：
#   cd mmdetection3d && python projects/PETR/tools/build-dataset.py
#
# 用法（本机 mini 数据验证）：
#   python projects/PETR/tools/build-dataset.py \
#       --root-path /home/zhangqiang/mmdetection3d/data/nuscenes \
#       --info-prefix HDmaps-final --version v1.0-mini
# -------------------------------------------------------------------------
import argparse

from data_converter.nuscenes_converter_seg import create_nuscenes_infos


def parse_args():
    parser = argparse.ArgumentParser(
        description='PETR BEVSeg 地图数据生成（mmdet3d 1.x 版）')
    parser.add_argument(
        '--root-path',
        default='/data/Dataset/nuScenes/',
        help='nuScenes 原始数据根目录（云服务器默认 /data/Dataset/nuScenes/）')
    parser.add_argument(
        '--info-prefix',
        default='HDmaps-final',
        help='输出 pkl 前缀（生成 <prefix>_infos_{train,val}.pkl + <prefix>/*.npz）')
    parser.add_argument(
        '--version',
        default='v1.0-trainval',
        help='nuScenes 数据版本：v1.0-trainval（全量）/ v1.0-mini（本地验证）')
    parser.add_argument(
        '--max-sweeps', type=int, default=10, help='每个关键帧的最大 sweep 数')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    print(f'[build-dataset] root_path  = {args.root_path}')
    print(f'[build-dataset] info_prefix= {args.info_prefix}')
    print(f'[build-dataset] version    = {args.version}')
    create_nuscenes_infos(
        args.root_path, args.info_prefix, version=args.version,
        max_sweeps=args.max_sweeps)
    print(f'[build-dataset] DONE: {args.info_prefix}_infos_{{train,val}}.pkl '
          f'under {args.root_path}')
