# ------------------------------------------------------------------------
# PETR 数据集（mmdet3d 1.x 移植版）
# 读取旧版 0.x 格式的 pkl（由 nuscenes_converter_seg.py / generate_sweep_pkl.py 生成）：
#   - info['lidar_path'] / ['token'] / ['timestamp'] / ['sweeps'] / ['cams'] / ['gt_boxes'] ...
#   - sweeps 为相机级列表：每帧 {CAM_X: {data_path, lidar2img, intrinsics, extrinsics, timestamp}}
# 适配 mmengine BaseDataset 接口：
#   - load_data_list()  读取 pkl（含 lane_ann_file）
#   - get_data_info()   产出供 1.x 管线使用的 input_dict
#   - get_ann_info()    0.x 逻辑 -> ann_info（gt_bboxes_3d 为 LiDARInstance3DBoxes）
# ------------------------------------------------------------------------
import os.path as osp
import pickle

import numpy as np

from mmengine.dataset import BaseDataset
from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes


@DATASETS.register_module()
class CustomNuScenesDataset(BaseDataset):
    """NuScenes 数据集（0.x pkl 格式），并额外提供相机内参/外参。

    相比 1.x 自带 NuScenesDataset，这里直接解析旧 0.x pkl 的字段
    （cams / lidar_path / sweeps / gt_boxes ...），
    因此不依赖 1.x 的 images/lidar_points/instances info 格式。
    """

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 classes=None,
                 load_interval=1,
                 with_velocity=True,
                 modality=None,
                 box_type_3d='LiDAR',
                 filter_empty_gt=True,
                 test_mode=False,
                 use_valid_flag=False,
                 **kwargs):
        self.with_velocity = with_velocity
        self.use_valid_flag = use_valid_flag
        self.modality = modality or dict(use_camera=False, use_lidar=True)
        self.box_type_3d = box_type_3d
        self.filter_empty_gt = filter_empty_gt
        self.load_interval = load_interval
        metainfo = dict(classes=classes) if classes is not None else None
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            metainfo=metainfo,
            test_mode=test_mode,
            # 关闭序列化：让 self.data_list 保持为普通列表，
            # 以便 get_data_info/get_ann_info 直接按 0.x 逻辑访问 info。
            serialize_data=False,
            **kwargs)
        # 兼容旧代码的 self.CLASSES
        self.CLASSES = classes if classes is not None else self.metainfo.get(
            'classes', None)

    def load_data_list(self):
        """加载 0.x 格式 pkl，返回 info 列表。"""
        # 注意：mmengine BaseDataset 已把 data_root 拼进 self.ann_file，
        # 这里直接使用，避免二次拼接。
        ann_file = self.ann_file
        with open(ann_file, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            infos = data['infos']
            self.metadata = data.get('metadata', {})
            # NuScenesMetric 需要 dataset_meta['version']（nuscenes devkit 版本）
            # 注意：self.metainfo 是 property，返回 deepcopy；必须直接改 _metainfo
            self._metainfo['version'] = self.metadata.get(
                'version', 'v1.0-mini')
        else:
            infos = list(data)
            self.metadata = {}
            self._metainfo['version'] = 'v1.0-mini'
        if self.load_interval > 1:
            infos = infos[::self.load_interval]
        return infos

    def get_data_info(self, index):
        """按旧 0.x 逻辑构造输入 dict（兼容 PETR 自定义变换 + 1.x 标准变换）。"""
        info = self.data_list[index]
        # 1.x 惯例：data_prefix 给 img/lidar 相对路径补前缀（如 samples/CAM_FRONT）
        # 注意：mmengine BaseDataset 已把 data_root 拼进 data_prefix，因此这里
        # 只在路径不包含 data_root 时才额外拼接，避免双拼。
        pts_prefix = self.data_prefix.get('pts', '')
        lidar_path = info['lidar_path']
        if pts_prefix and not lidar_path.startswith(pts_prefix):
            lidar_path = osp.join(pts_prefix, lidar_path)
        if (self.data_root is not None and not osp.isabs(lidar_path)
                and not lidar_path.startswith(self.data_root)):
            lidar_path = osp.join(self.data_root, lidar_path)
        input_dict = dict(
            # NuScenesMetric 用 sample_idx 作为 1.x val pkl data_list 的整数索引
            # 取 token；0.x pkl 与 1.x pkl 由同一转换器生成、顺序一致。
            sample_idx=index,
            pts_filename=lidar_path,
            sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            # 1.x test 管线没有 LoadAnnotations3D，需显式把 box_type_3d 放进
            # 结果，才能被 Pack3DDetInputs 收进 metainfo（get_bboxes 要用）
            box_type_3d=self.box_type_3d,
        )

        if self.modality.get('use_camera', False):
            image_paths, lidar2img_rts, intrinsics = [], [], []
            extrinsics, img_timestamp = [], []
            images = dict()
            for cam_type, cam_info in info['cams'].items():
                img_timestamp.append(cam_info['timestamp'] / 1e6)
                cam_prefix = self.data_prefix.get(
                    cam_type, self.data_prefix.get('img', ''))
                data_path = cam_info['data_path']
                if cam_prefix and not data_path.startswith(cam_prefix):
                    data_path = osp.join(cam_prefix, data_path)
                if (self.data_root is not None and not osp.isabs(data_path)
                        and not data_path.startswith(self.data_root)):
                    data_path = osp.join(self.data_root, data_path)
                image_paths.append(data_path)
                # lidar -> cam 外参
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                intrinsics.append(viewpad)
                extrinsics.append(lidar2cam_rt)
                lidar2img_rts.append(lidar2img_rt)
                # 1.x LoadMultiViewImageFromFiles 需要的 images dict
                images[cam_type] = dict(
                    img_path=data_path,
                    cam2img=viewpad.astype(np.float32),
                    lidar2cam=lidar2cam_rt.astype(np.float32),
                    timestamp=cam_info['timestamp'] / 1e6,
                )

            input_dict.update(
                dict(
                    images=images,
                    img_timestamp=img_timestamp,
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    intrinsics=intrinsics,
                    extrinsics=extrinsics,
                ))

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos
        return input_dict

    def get_ann_info(self, index):
        """0.x NuScenesDataset 的标注解析逻辑。"""
        info = self.data_list[index]
        if self.use_valid_flag:
            mask = info['valid_flag']
        else:
            mask = info['num_lidar_pts'] > 0
        gt_bboxes_3d = info['gt_boxes'][mask].copy()
        gt_names_3d = info['gt_names'][mask]
        gt_labels_3d = np.array(
            [self.CLASSES.index(n) if n in self.CLASSES else -1
             for n in gt_names_3d],
            dtype=np.int64)
        if self.with_velocity:
            gt_velocity = info['gt_velocity'][mask].copy()
            nan_mask = np.isnan(gt_velocity[:, 0])
            gt_velocity[nan_mask] = [0.0, 0.0]
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity],
                                          axis=-1)  # (N, 9)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d,
            box_dim=gt_bboxes_3d.shape[-1],
            origin=(0.5, 0.5, 0.5))
        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_bboxes_3d_isvalid=mask)
        return anns_results


@DATASETS.register_module()
class MultiCustomNuScenesDataset(CustomNuScenesDataset):
    """在 CustomNuScenesDataset 基础上增加车道/地图标注（lane_ann_file）。"""

    def __init__(self, lane_ann_file=None, **kwargs):
        self.lane_ann_file = lane_ann_file
        self.lane_infos = []
        super().__init__(**kwargs)

    def load_data_list(self):
        data_list = super().load_data_list()
        if self.lane_ann_file is not None:
            lane_path = self.lane_ann_file
            if (self.data_root is not None and not osp.isabs(lane_path)
                    and not lane_path.startswith(self.data_root)):
                lane_path = osp.join(self.data_root, lane_path)
            with open(lane_path, 'rb') as f:
                lane_data = pickle.load(f)
            if isinstance(lane_data, dict):
                self.lane_infos = lane_data['infos']
            else:
                self.lane_infos = list(lane_data)
        return data_list

    def get_data_info(self, index):
        input_dict = super().get_data_info(index)
        if self.lane_infos:
            lane_info = self.lane_infos[index]
            input_dict['map_filename'] = lane_info['maps']['map_mask']
        return input_dict
