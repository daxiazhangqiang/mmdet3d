# ------------------------------------------------------------------------
# PETR 数据加载管线（mmdet3d 1.x 移植版）
# 移植自旧版 projects/mmdet3d_plugin/datasets/pipelines/loading.py：
#   - LoadMapsFromFiles                （读取 map npz -> maps/gt_map）
#   - LoadMapsFromFiles_flattenf200f3  （BEVSeg 用：200x200 展平 + 二值化）
#   - LoadMultiViewImageFromMultiSweepsFiles （多扫帧图像加载，读相机级 sweeps）
# 均按 1.x 风格：继承 mmcv.transforms.BaseTransform，实现 transform()，
# 并通过 mmdet3d.registry.TRANSFORMS 注册。
# ------------------------------------------------------------------------
import numpy as np
import torch
from einops import rearrange

from mmcv.transforms import BaseTransform
from mmdet3d.datasets.transforms import Pack3DDetInputs
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadMapsFromFiles(BaseTransform):
    """从 npz 加载 BEV 地图掩码（多尺度块）。"""

    def __init__(self, k=None):
        self.k = k

    def transform(self, results):
        map_filename = results['map_filename']
        maps = np.load(map_filename)
        map_mask = maps['arr_0'].astype(np.float32)

        maps = map_mask.transpose((2, 0, 1))
        results['gt_map'] = maps
        maps = rearrange(maps, 'c (h h1) (w w2) -> (h w) c h1 w2 ',
                         h1=16, w2=16)
        maps = maps.reshape(256, 3 * 256)
        results['map_shape'] = maps.shape
        results['maps'] = maps
        return results


@TRANSFORMS.register_module()
class LoadMapsFromFiles_flattenf200f3(BaseTransform):
    """BEVSeg 用：地图展平为 3 通道并二值化（背景/前景翻转）。

    Args:
        k: 保留参数（兼容旧配置）。
        lane_map_size (int): 输出 BEV 车道图边长。生成的地图 npz 是 200x200，
            但 Lite 版 head 输出为 lane_map_size=64/100 → 这里把每通道
            resize 到 lane_map_size 再展平，保证 GT 与 all_lane_preds 形状一致。
            - 全量 BEVSeg（petrv2_BEVseg.py）lane_map_size=200 → 不缩放（默认）。
            - Lite 基线 lane_map_size=100 → resize 200→100。
            - Lite d1q256 lane_map_size=64 → resize 200→64。
        resize_method (str): 'nearest'（默认，二值掩码保真）或 'area'。
    """

    def __init__(self, k=None, lane_map_size=200, resize_method='nearest'):
        self.k = k
        self.lane_map_size = int(lane_map_size)
        self.resize_method = resize_method

    def transform(self, results):
        import cv2
        map_filename = results['map_filename']
        maps = np.load(map_filename)
        map_mask = maps['arr_0'].astype(np.float32)

        maps = map_mask.transpose((2, 0, 1))  # (3, 200, 200)
        if self.lane_map_size != 200:
            interp = cv2.INTER_NEAREST if self.resize_method == 'nearest' \
                else cv2.INTER_AREA
            maps = np.stack([
                cv2.resize(m, (self.lane_map_size, self.lane_map_size),
                           interpolation=interp) for m in maps
            ])
        results['gt_map'] = maps  # 原始（车道=1），供 eval 计算 IoU
        maps = maps.reshape(3, -1)
        maps[maps >= 0.5] = 1
        maps[maps < 0.5] = 0
        maps = 1 - maps
        results['map_shape'] = maps.shape
        results['maps'] = maps
        return results


@TRANSFORMS.register_module()
class Pack3DDetInputs_lane(Pack3DDetInputs):
    """在 Pack3DDetInputs 基础上把车道 GT 一起装进 data_samples。

    - data_samples.maps   : (3, lane_map_size^2) 二值化并翻转后的地图（loss 目标，
      与 PETRHead_seg.loss 的 gt_lane_list 形状一致）
    - data_samples.gt_map : (3, lane_map_size, lane_map_size) 原始地图（车道=1，
      供 eval 阶段 LaneSegMetric 计算逐类 IoU）
    其余键（img / meta）走父类逻辑。
    """

    def pack_single_results(self, results):
        lane_keys = {}
        for k in ('maps', 'gt_map'):
            if k in results:
                lane_keys[k] = results.pop(k)
        packed = super().pack_single_results(results)
        for k, v in lane_keys.items():
            arr = np.ascontiguousarray(np.asarray(v, dtype=np.float32))
            setattr(packed['data_samples'], k, torch.from_numpy(arr))
        return packed


@TRANSFORMS.register_module()
class LoadMultiViewImageFromMultiSweepsFiles(BaseTransform):
    """Load multi channel images from a list of separate channel files.

    读相机级 sweeps（30f pkl 里每个 sweep 为 {CAM_X: {...}}），
    将历史帧图像拼接到当前帧后，并同步扩展 lidar2img/intrinsics/extrinsics。
    """

    def __init__(self,
                 sweeps_num=5,
                 to_float32=False,
                 file_client_args=dict(backend='disk'),
                 pad_empty_sweeps=False,
                 sweep_range=[3, 27],
                 sweeps_id=None,
                 color_type='unchanged',
                 sensors=[
                     'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                     'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
                 ],
                 test_mode=True,
                 prob=1.0):
        self.sweeps_num = sweeps_num
        self.to_float32 = to_float32
        self.color_type = color_type
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.pad_empty_sweeps = pad_empty_sweeps
        self.sensors = sensors
        self.test_mode = test_mode
        self.sweeps_id = sweeps_id
        self.sweep_range = sweep_range
        self.prob = prob
        if self.sweeps_id:
            assert len(self.sweeps_id) == self.sweeps_num

    def transform(self, results):
        import mmcv
        sweep_imgs_list = []
        timestamp_imgs_list = []
        imgs = results['img']
        img_timestamp = results['img_timestamp']
        lidar_timestamp = results['timestamp']
        img_timestamp = [
            lidar_timestamp - timestamp for timestamp in img_timestamp
        ]
        sweep_imgs_list.extend(imgs)
        timestamp_imgs_list.extend(img_timestamp)
        nums = len(imgs)
        if self.pad_empty_sweeps and len(results['sweeps']) == 0:
            for i in range(self.sweeps_num):
                sweep_imgs_list.extend(imgs)
                mean_time = (self.sweep_range[0] +
                             self.sweep_range[1]) / 2.0 * 0.083
                timestamp_imgs_list.extend(
                    [time + mean_time for time in img_timestamp])
                for j in range(nums):
                    results['filename'].append(results['filename'][j])
                    results['lidar2img'].append(
                        np.copy(results['lidar2img'][j]))
                    results['intrinsics'].append(
                        np.copy(results['intrinsics'][j]))
                    results['extrinsics'].append(
                        np.copy(results['extrinsics'][j]))
        else:
            if self.sweeps_id:
                choices = self.sweeps_id
            elif len(results['sweeps']) <= self.sweeps_num:
                choices = np.arange(len(results['sweeps']))
            elif self.test_mode:
                choices = [
                    int((self.sweep_range[0] + self.sweep_range[1]) / 2) - 1
                ]
            else:
                if np.random.random() < self.prob:
                    if self.sweep_range[0] < len(results['sweeps']):
                        sweep_range = list(
                            range(
                                self.sweep_range[0],
                                min(self.sweep_range[1],
                                    len(results['sweeps']))))
                    else:
                        sweep_range = list(
                            range(self.sweep_range[0], self.sweep_range[1]))
                    choices = np.random.choice(
                        sweep_range, self.sweeps_num, replace=False)
                else:
                    choices = [
                        int((self.sweep_range[0] + self.sweep_range[1]) / 2) -
                        1
                    ]

            for idx in choices:
                sweep_idx = min(idx, len(results['sweeps']) - 1)
                sweep = results['sweeps'][sweep_idx]
                if len(sweep.keys()) < len(self.sensors):
                    sweep = results['sweeps'][sweep_idx - 1]
                results['filename'].extend(
                    [sweep[sensor]['data_path'] for sensor in self.sensors])

                img = np.stack([
                    mmcv.imread(sweep[sensor]['data_path'], self.color_type)
                    for sensor in self.sensors
                ],
                               axis=-1)

                if self.to_float32:
                    img = img.astype(np.float32)
                img = [img[..., i] for i in range(img.shape[-1])]
                sweep_imgs_list.extend(img)
                sweep_ts = [
                    lidar_timestamp - sweep[sensor]['timestamp'] / 1e6
                    for sensor in self.sensors
                ]
                timestamp_imgs_list.extend(sweep_ts)
                for sensor in self.sensors:
                    results['lidar2img'].append(sweep[sensor]['lidar2img'])
                    results['intrinsics'].append(sweep[sensor]['intrinsics'])
                    results['extrinsics'].append(sweep[sensor]['extrinsics'])
        results['img'] = sweep_imgs_list
        results['timestamp'] = timestamp_imgs_list

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(to_float32={self.to_float32}, '
        repr_str += f"color_type='{self.color_type}')"
        return repr_str
