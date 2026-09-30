# ------------------------------------------------------------------------
# BEVOCC 单目数据集（占位/粗略版）
#
# 读取 pkl（dict 含 'infos'，或直接是 info 列表）。每个 info 需含：
#   - 单目图像：info['img_path']（或 info['cams'][cam_type]['data_path']）
#   - 相机参数：info['cam2img'] / info['lidar2cam']（list[3x3 / 4x4]）
#               （或 PETR 0.x 风格 info['cams'][cam]['cam_intrinsic'] +
#                sensor2lidar_rotation/translation，会自动换算）
#   - 可选 GT：info['bev_occ_path']（BEV OCC GT 路径，npy/npz）
#
# 注意：这是数据格式占位实现，等真实数据准备好后按实际 pkl 字段调整。
# ------------------------------------------------------------------------
import os.path as osp
import pickle

import numpy as np

from mmengine.dataset import BaseDataset
from mmdet3d.registry import DATASETS

from .bev_classes import (BEVOCC_CLASSES, BEVOCC_PALETTE, BEVOCC_UNKNOWN_COLOR,
                          BEVOCC_UNKNOWN_NAME)


@DATASETS.register_module()
class BEVOCCMonoDataset(BaseDataset):
    """BEVOCC 单目数据集（0.x 风格 pkl，单相机）。"""

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 classes=None,
                 cam_type='CAM_FRONT',
                 test_mode=False,
                 **kwargs):
        self.cam_type = cam_type
        metainfo = dict(classes=classes) if classes is not None else None
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            metainfo=metainfo,
            test_mode=test_mode,
            # 关闭序列化，直接按 0.x 逻辑访问 info
            serialize_data=False,
            **kwargs)
        self.CLASSES = classes if classes is not None else self.metainfo.get(
            'classes', None)

    def load_data_list(self):
        with open(self.ann_file, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            infos = data['infos']
            self._metainfo['version'] = data.get('metadata',
                                                 {}).get('version',
                                                         'v1.0-mini')
        else:
            infos = list(data)
        return infos

    def get_data_info(self, index):
        info = self.data_list[index]

        # ---- 单目图像路径 ----
        if 'img_path' in info:
            img_path = info['img_path']
        else:
            img_path = info['cams'][self.cam_type]['data_path']
        prefix = self.data_prefix.get(self.cam_type,
                                      self.data_prefix.get('img', ''))
        if prefix and not img_path.startswith(prefix):
            img_path = osp.join(prefix, img_path)
        if (self.data_root is not None and not osp.isabs(img_path)
                and not img_path.startswith(self.data_root)):
            img_path = osp.join(self.data_root, img_path)

        # ---- 相机内外参 ----
        if 'cam2img' in info and 'lidar2cam' in info:
            cam2img = info['cam2img']
            lidar2cam = info['lidar2cam']
        else:
            cam_info = info['cams'][self.cam_type]
            lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
            lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T
            lidar2cam_rt[3, :3] = -lidar2cam_t
            intrinsic = cam_info['cam_intrinsic']
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            cam2img = [viewpad]
            lidar2cam = [lidar2cam_rt]

        input_dict = dict(
            sample_idx=index,
            img_path=img_path,
            cam2img=cam2img,
            lidar2cam=lidar2cam,
            box_type_3d='LiDAR',
        )

        # ---- 可选 GT ----
        if 'bev_occ_path' in info:
            input_dict['bev_occ_path'] = info['bev_occ_path']
        return input_dict


# ------------------------------------------------------------------------
# BEVOCC ScanNet 数据集（读取 bevocc_v2_infos.json，OccScanNet BEV OCC v2）
#
# 数据（由 projects/BEVOCC/tools/prepare_bev_v2.py 生成，2026-08 定版）：
#   - 图像：data/OccScanNet/posed_images/{scene}/{frame}.jpg（1296x968）
#   - BEV OCC GT：data/OccScanNet/bev_label_v2/{scene}/{frame}.png（64x64 uint8，
#     值 0/2=可通行, 1,3~11=障碍, 255=unknown(ignore)）
#   - 索引：data/OccScanNet/bevocc_v2_infos.json（含 meta + data_list，每条含
#     img_path/bev_path/split/cam2ego/cam_pose/intrinsic/voxel_origin/voxel_size）
#
# 相机约定（供 BEVOCCHead 3D 位置编码）：
#   - cam2img   = intrinsic[:3,:3]（3x3 内参）
#   - lidar2cam = inv(cam2ego)（ego/voxel-box 系 -> 相机；cam2ego 已含 voxel_origin）
#   - lidar2img 由 BEVOCCHead._get_img_metas 从 cam2img/lidar2cam 计算
# ------------------------------------------------------------------------
@DATASETS.register_module()
class BEVOCCScanNetDataset(BaseDataset):
    """OccScanNet BEV OCC v2 单目数据集（读 bevocc_v2_infos.json）。

    Args:
        ann_file (str): bevocc_v2_infos.json 路径。
        pipeline (list[dict]): 数据管线（LoadBEVOCCImage/ResizeBEVOCC/
            LoadBEVOCCAnnotations/PackBEVOCCInputs）。
        data_root (str): 数据根目录（data/OccScanNet）。
        data_prefix (dict): 默认 dict(img='')，img 相对 data_root。
        split (str): 只取 json 中该 split 的样本（'train'/'val'）。
        indices (int|list): 快速验证时取前 N 条（BaseDataset 支持）。
        test_mode (bool): 是否测试模式。
    """

    # 类别为缩减后 10 类（empty->floor、ceiling->wall，floor 在 index 0），
    # 定义/配色/标签映射统一在 bev_classes.py（训练/评测/可视化同口径）。
    METAINFO = dict(
        grid=(64, 64),
        classes=BEVOCC_CLASSES,
        palette=BEVOCC_PALETTE,
        ignore_index=255,
        ignore_color=(150, 150, 150))  # 提亮灰, 与 BEVOCC_UNKNOWN_COLOR 一致

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 data_prefix=dict(img=''),
                 split='train',
                 unknown_to=255,
                 test_mode=False,
                 **kwargs):
        self.split = split
        self.unknown_to = unknown_to
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            data_prefix=data_prefix,
            test_mode=test_mode,
            serialize_data=False,
            **kwargs)
        # unknown 作为可学习类别时，METAINFO 追加 unknown 类名/配色，
        # 保证 hook/可视化能正确着色（self.metainfo 是 deepcopy，改 _metainfo）。
        if unknown_to is not None and unknown_to != 255:
            self._metainfo = dict(self._metainfo)
            self._metainfo['classes'] = tuple(
                list(self._metainfo['classes']) + [BEVOCC_UNKNOWN_NAME])
            self._metainfo['palette'] = list(self._metainfo['palette']) + [
                BEVOCC_UNKNOWN_COLOR]

    def load_data_list(self):
        """从 bevocc_v2_infos.json 加载 data_list，并按 split 过滤。"""
        from mmengine.fileio import load
        data = load(self.ann_file)
        data_list = data['data_list']
        if self.split:
            data_list = [
                info for info in data_list
                if info.get('split', '') == self.split
            ]
        return data_list

    def get_data_info(self, index):
        """解析为管线输入 dict（img_path / bev_occ_path / 相机内外参）。"""
        info = self.data_list[index]
        img_prefix = self.data_prefix.get('img', '')
        if img_prefix:
            img_path = osp.join(img_prefix, info['img_path'])
        else:
            img_path = osp.join(self.data_root, info['img_path'])
        bev_occ_path = info['bev_path']
        if not osp.isabs(bev_occ_path):
            bev_occ_path = osp.join(self.data_root, bev_occ_path)

        # 相机：cam2img = intrinsic[:3,:3]；lidar2cam = inv(cam2ego)
        intrinsic = np.asarray(info['intrinsic'], dtype=np.float64)
        cam2img = intrinsic[:3, :3]
        cam2ego = np.asarray(info['cam2ego'], dtype=np.float64)
        lidar2cam = np.linalg.inv(cam2ego)

        return dict(
            img_path=img_path,
            bev_occ_path=bev_occ_path,
            cam2img=[cam2img],
            lidar2cam=[lidar2cam],
            # BEV 网格世界几何：供 CheckAnnBeforeIterHook 等把 BEV 标注
            # 通过 cam2ego 投影到图像做可视化
            voxel_origin=np.asarray(info['voxel_origin'], dtype=np.float64),
            voxel_size=float(info.get('voxel_size', 0.075)),
            img_shape=(int(info.get('img_h', 968)),
                       int(info.get('img_w', 1296))),
            sample_idx=int(info['sample_idx']),
            box_type_3d='LiDAR')
