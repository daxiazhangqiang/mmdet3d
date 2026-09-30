# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
import torch
from mmengine.hooks import Hook
from mmengine.logging import print_log
from mmengine.runner import Runner
from mmengine.utils import mkdir_or_exist

from mmdet3d.registry import HOOKS

# COCO 17-keypoint skeleton connections (keypoint index pairs)
COCO_SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
    (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
    (1, 3), (2, 4), (3, 5), (4, 6),
]

# WIDER Face 5-point colors (BGR format for cv2, from widerface_5pt_keypoints.py)
FACE_KPT_COLORS_BGR = [
    (255, 0, 255),    # 0: left_eye    (RGB 255,0,255)
    (0, 255, 0),      # 1: right_eye   (RGB 0,255,0)
    (0, 0, 255),      # 2: nose        (RGB 0,0,255)
    (255, 255, 255),  # 3: left_mouth  (RGB 255,255,255)
    (0, 255, 255),    # 4: right_mouth (RGB 0,255,255)
]


def _draw_coco_skeleton(img: np.ndarray,
                        kpts: np.ndarray,
                        kpts_vis: np.ndarray = None) -> None:
    """Draw COCO 17-keypoint skeleton on image.

    Args:
        img (np.ndarray): Image in HWC BGR format (modified in-place).
        kpts (np.ndarray): Keypoints array of shape (N_person, 17, 2).
        kpts_vis (np.ndarray, optional): Visibility array of shape
            (N_person, 17). vis>0 means visible.
    """
    for person_idx, person_kpts in enumerate(kpts):
        # Draw skeleton connections
        for (i, j) in COCO_SKELETON:
            ki = person_kpts[i]
            kj = person_kpts[j]
            vi = kpts_vis[person_idx, i] if kpts_vis is not None else 1
            vj = kpts_vis[person_idx, j] if kpts_vis is not None else 1
            if vi > 0 and vj > 0 and ki[0] > 0 and ki[1] > 0 and kj[0] > 0 and kj[1] > 0:
                pt1 = (int(ki[0]), int(ki[1]))
                pt2 = (int(kj[0]), int(kj[1]))
                cv2.line(img, pt1, pt2, (0, 255, 255), 1, cv2.LINE_AA)
        # Draw keypoints
        for kp_idx, kp in enumerate(person_kpts):
            vis = kpts_vis[person_idx, kp_idx] if kpts_vis is not None else 1
            if vis > 0 and kp[0] > 0 and kp[1] > 0:
                cv2.circle(img, (int(kp[0]), int(kp[1])), 3, (0, 0, 255), -1)


def _draw_face_keypoints(img: np.ndarray,
                         kpts: np.ndarray,
                         kpts_vis: np.ndarray = None) -> None:
    """Draw WIDER Face 5-point landmarks on image.

    Visible keypoints: solid circle.
    Invisible keypoints: hollow circle.
    Keypoints with coordinates <= 0 are skipped.

    Args:
        img (np.ndarray): Image in HWC BGR format (modified in-place).
        kpts (np.ndarray): Keypoints array of shape (N_face, 5, 2).
        kpts_vis (np.ndarray, optional): Visibility array of shape
            (N_face, 5). vis>0 means visible.
    """
    for face_idx, face_kpts in enumerate(kpts):
        for kp_idx, kp in enumerate(face_kpts):
            if kp[0] <= 0 or kp[1] <= 0:
                continue
            vis = kpts_vis[face_idx, kp_idx] if kpts_vis is not None else 1
            color = FACE_KPT_COLORS_BGR[kp_idx] if kp_idx < len(FACE_KPT_COLORS_BGR) else (255, 255, 255)
            pt = (int(kp[0]), int(kp[1]))
            if vis > 0:
                cv2.circle(img, pt, 3, color, -1)      # solid
            else:
                cv2.circle(img, pt, 3, color, 1)       # hollow


def _get_meta_by_flag(data_sample, dataset_meatinfo):
    """按 dataset_flag 取对应子数据集的 metainfo（classes/palette 等）。"""
    dataset_flag = getattr(data_sample, 'dataset_flag', None)
    if dataset_flag is not None and dataset_meatinfo is not None:
        origin_metainfo = dataset_meatinfo.get('origin_metainfo', [])
        if dataset_flag < len(origin_metainfo):
            return origin_metainfo[dataset_flag]
        return {}
    return dataset_meatinfo or {}


def _draw_instances(img: np.ndarray,
                    data_sample,
                    dataset_meatinfo=None) -> np.ndarray:
    """画 gt_instances（bbox + 关键点），返回绘制后的图像副本。"""
    drawn = img.copy()
    meta_infos = _get_meta_by_flag(data_sample, dataset_meatinfo)
    class_names = meta_infos.get('classes') or meta_infos.get('CLASSES') or []
    palette = meta_infos.get('palette') or meta_infos.get('PALETTE') or []
    gt_instances = getattr(data_sample, 'gt_instances', None)
    if gt_instances is not None:
        # Draw bboxes
        bboxes = getattr(gt_instances, 'bboxes', None)
        labels = getattr(gt_instances, 'labels', None)
        if bboxes is not None and len(bboxes) > 0:
            bboxes_np = bboxes.cpu().numpy() if isinstance(
                bboxes, torch.Tensor) else np.array(bboxes)
            labels_np = labels.cpu().numpy() if isinstance(
                labels, torch.Tensor) else (
                    np.array(labels) if labels is not None else None)
            for i, box in enumerate(bboxes_np):
                x1, y1, x2, y2 = [int(v) for v in box[:4]]
                label_id = int(labels_np[i]) if labels_np is not None else 0
                # Use class_name for label text, fallback to cls_{id}
                if label_id < len(class_names):
                    label_text = class_names[label_id]
                else:
                    label_text = f'cls_{label_id}'
                # Use palette for color, fallback to green
                # palette 为 RGB，OpenCV 用 BGR -> 反转通道
                if label_id < len(palette):
                    color = tuple(palette[label_id])[::-1]
                else:
                    color = (0, 255, 0)
                # Resolve label_text: str -> use directly, dict -> use ['name']
                if isinstance(label_text, dict):
                    label_text = label_text.get('name', None)
                if label_text is not None and isinstance(label_text, str):
                    cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(drawn, label_text, (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)

        # Draw keypoints
        keypoints = getattr(gt_instances, 'keypoints', None)
        keypoints_visible = getattr(gt_instances, 'keypoints_visible', None)
        if keypoints is not None and len(keypoints) > 0:
            kpts = keypoints.cpu().numpy() if isinstance(
                keypoints, torch.Tensor) else np.array(keypoints)
            kpts_vis = (keypoints_visible.cpu().numpy()
                        if isinstance(keypoints_visible, torch.Tensor)
                        else (np.array(keypoints_visible)
                              if keypoints_visible is not None else None))
            num_kpts = kpts.shape[1] if kpts.ndim == 3 else kpts.shape[0]

            if num_kpts == 17:
                # COCO 17-keypoint skeleton
                _draw_coco_skeleton(drawn, kpts, kpts_vis)
            elif num_kpts == 5:
                # WIDER Face 5-point landmarks
                _draw_face_keypoints(drawn, kpts, kpts_vis)
    return drawn


def _default_vis_fn(img: np.ndarray,
                    data_sample,
                    out_file: str,
                    dataset_meatinfo=None) -> None:
    """默认可视化函数：画 bboxes / labels / keypoints（保持原功能）。"""
    drawn = _draw_instances(img, data_sample, dataset_meatinfo)
    cv2.imwrite(out_file, drawn)


def _draw_seg_ann(img: np.ndarray,
                  data_sample,
                  dataset_meatinfo=None) -> np.ndarray:
    """把 gt_seg_map（[H,W]=[96,160]，1/4 尺度）按训练 letterbox 放大到输入
    图像尺寸并半透明叠加。pad 区(255) 显示为深色。返回绘制后的图像副本。"""
    seg = getattr(data_sample, 'gt_seg_map', None)
    if seg is None:
        return img
    if isinstance(seg, torch.Tensor):
        seg = seg.cpu().numpy()
    meta_infos = _get_meta_by_flag(data_sample, dataset_meatinfo)
    palette = meta_infos.get('palette') or meta_infos.get('PALETTE') or []
    if not palette:
        return img
    h, w = img.shape[:2]
    seg_big = cv2.resize(seg.astype(np.uint8), (w, h),
                         interpolation=cv2.INTER_NEAREST)
    color = np.zeros((h, w, 3), dtype=np.uint8)
    mask_ign = seg_big == 255
    for c, col in enumerate(palette):
        m = (seg_big == c) & (~mask_ign)
        if m.any():
            color[m] = col[::-1]  # palette 为 RGB，OpenCV 用 BGR -> 反转
    color[mask_ign] = (40, 40, 40)
    return cv2.addWeighted(img, 0.5, color, 0.5, 0)


# BEV OCC 标注投影到图像时使用的代表高度（**世界 Z**，米）。
# 0.0 = 地面平面：与 check_bevocc_pipeline / check_bevocc_v2 的投影一致，
# 让标注锚定在地面（不再悬空）。
BEV_VIS_Z = 0.0


def _draw_bevocc_ann(img: np.ndarray,
                     data_sample,
                     dataset_meatinfo=None) -> np.ndarray:
    """用相机外参把 BEV 2D OCC 标注（64x64，坐标系为 ego/voxel）投影到图像。

    BEV 格 (iy, ix) 的 ego 3D 坐标 =
        ((ix+0.5)*voxel_size, (iy+0.5)*voxel_size, z)；
    lidar2cam=inv(cam2ego) 的 ego 系已含 -voxel_origin 平移，格中心只取网格偏移
    （不能再加 voxel_origin，否则重复平移会整体偏上）；用 lidar2img = cam2img @
    lidar2cam 投影到像素，在对应位置画类色圆点。
    投影平面取地面 Z=0（z = BEV_VIS_Z - voxel_origin[2]），并画出 floor(0) 作为
    地面锚点，避免标注看起来悬空。只跳过 unknown(255)。
    """
    bev = getattr(data_sample, 'bev_occ', None)
    if bev is None:
        return img
    if isinstance(bev, torch.Tensor):
        bev = bev.cpu().numpy()
    meta = getattr(data_sample, 'metainfo', {}) or {}
    cam2img = meta.get('cam2img')
    lidar2cam = meta.get('lidar2cam')
    voxel_origin = meta.get('voxel_origin')
    voxel_size = meta.get('voxel_size')
    if (cam2img is None or lidar2cam is None or voxel_origin is None
            or voxel_size is None):
        return img
    cam2img = np.asarray(cam2img[0], dtype=np.float64)      # (3,3)
    lidar2cam = np.asarray(lidar2cam[0], dtype=np.float64)  # (4,4)
    voxel_origin = np.asarray(voxel_origin, dtype=np.float64)
    voxel_size = float(voxel_size)
    meta_infos = _get_meta_by_flag(data_sample, dataset_meatinfo)
    palette = meta_infos.get('palette') or meta_infos.get('PALETTE') or []

    lidar2img = cam2img @ lidar2cam[:3, :]  # (3,4) ego -> 像素
    # ego 系格中心 = 网格偏移 g（勿加 voxel_origin）；世界 Z -> ego Z
    z = BEV_VIS_Z - voxel_origin[2]
    drawn = img.copy()
    NY, NX = bev.shape
    for iy in range(NY):
        for ix in range(NX):
            c = int(bev[iy, ix])
            if c == 255:  # unknown 跳过（floor/障碍全部画出，地面有锚点）
                continue
            ex = (ix + 0.5) * voxel_size
            ey = (iy + 0.5) * voxel_size
            p = lidar2img @ np.array([ex, ey, z, 1.0])
            if p[2] <= 0:
                continue
            u, v = int(p[0] / p[2]), int(p[1] / p[2])
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                col = palette[c] if c < len(palette) else (0, 255, 0)
                cv2.circle(drawn, (u, v), 2 if c == 0 else 3,
                           tuple(int(x) for x in col)[::-1], -1)
    return drawn


def _multitask_vis_fn(img: np.ndarray,
                      data_sample,
                      out_file: str,
                      dataset_meatinfo=None) -> None:
    """多任务可视化：bbox/关键点 + 语义分割 + BEV OCC（向后兼容）。

    与原 _default_vis_fn 的差异：额外叠加 gt_seg_map（若有）和把 bev_occ
    通过相机外参投影到图像（若有）。无这些标注时行为与原版完全一致。
    """
    drawn = _draw_instances(img, data_sample, dataset_meatinfo)
    drawn = _draw_seg_ann(drawn, data_sample, dataset_meatinfo)
    drawn = _draw_bevocc_ann(drawn, data_sample, dataset_meatinfo)
    cv2.imwrite(out_file, drawn)


def _denorm_image(img_tensor: torch.Tensor,
                  data_sample,
                  mean: Optional[Sequence[float]] = None,
                  std: Optional[Sequence[float]] = None) -> np.ndarray:
    """Denormalize image tensor back to uint8 BGR format for visualization.

    Args:
        img_tensor (torch.Tensor): Image tensor, normalized.
        data_sample: Data sample with metainfo containing ``img_norm_cfg``.
        mean (Sequence[float], optional): Mean values for denormalization.
            Defaults to None (no denormalization applied).
        std (Sequence[float], optional): Std values for denormalization.
            Defaults to None (no denormalization applied).

    Returns:
        np.ndarray: Denormalized image in HWC BGR uint8 format.
    """
    img = img_tensor.cpu().numpy()
    # Handle both CHW (first dim == 3) and HWC (last dim == 3) formats
    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)  # CHW -> HWC

    # Determine normalization params: explicit args > metainfo > skip
    if mean is not None and std is not None:
        mean_arr = np.array(mean, dtype=np.float32)
        std_arr = np.array(std, dtype=np.float32)
        img = img * std_arr + mean_arr
    else:
        # Try to get normalization params from metainfo
        metainfo = getattr(data_sample, 'metainfo', {}) or {}
        img_norm_cfg = metainfo.get('img_norm_cfg', None)
        if img_norm_cfg is not None:
            print_log(
                '[CheckAnnBeforeIterHook] Using img_norm_cfg from '
                'data_sample.metainfo to denormalize image: '
                f'mean={img_norm_cfg.get("mean")}, '
                f'std={img_norm_cfg.get("std")}',
                logger='current')
            mean_arr = np.array(img_norm_cfg.get('mean', [0, 0, 0]),
                                dtype=np.float32)
            std_arr = np.array(img_norm_cfg.get('std', [1, 1, 1]),
                               dtype=np.float32)
            img = img * std_arr + mean_arr
        # else: mean and std are both None, no denormalization needed

    img = np.clip(img, 0, 255).astype(np.uint8)
    # default color channel is bgr from mmcv pipeline
    return img


@HOOKS.register_module()
class CheckAnnBeforeIterHook(Hook):
    """A hook to visualize annotations on training images before each
    iteration and save them to disk for manual inspection.

    This hook is designed to help debug data pipeline issues such as
    annotation offset after resize/pad, missing annotations, etc.
    It will NOT display images with cv2.imshow or plt.show.

    Args:
        out_dir (str): Directory to save visualized images.
        max_vis_samples (int): Maximum number of samples to visualize.
            Once exceeded, the hook will stop drawing. Defaults to 100.
        interval (int): Visualize every ``interval`` iterations.
            Defaults to 1 (every iteration).
        enabled (bool): Whether to enable visualization. Can be toggled
            without modifying config. Defaults to True.
        vis_fn (callable, optional): Custom visualization function with
            signature ``vis_fn(img, data_sample, out_file)``.
            ``img`` is a HWC BGR uint8 numpy array.
            ``data_sample`` is a DetDataSample with annotations.
            If None, uses :func:`_default_vis_fn`.
        rgb_to_bgr (bool): Whether to convert RGB to BGR before calling
            vis_fn. If your custom vis_fn expects RGB, set to False.
            Defaults to True (compatible with OpenCV drawing).
        mean (Sequence[float], optional): Mean values for image
            denormalization. If None, will try to read from
            ``data_sample.metainfo.img_norm_cfg``. Defaults to None.
        std (Sequence[float], optional): Std values for image
            denormalization. If None, will try to read from
            ``data_sample.metainfo.img_norm_cfg``. Defaults to None.
    """

    def __init__(self,
                 out_dir: str,
                 max_vis_samples: int = 100,
                 interval: int = 1,
                 enabled: bool = True,
                 vis_fn: Optional[Callable] = None,
                 rgb_to_bgr: bool = False,
                 mean: Optional[Sequence[float]] = None,
                 std: Optional[Sequence[float]] = None):
        self.out_dir = out_dir
        self.max_vis_samples = max_vis_samples
        self.interval = interval
        self.enabled = enabled
        # 默认多任务可视化（bbox/关键点 + seg + bevocc），向后兼容
        self.vis_fn = vis_fn if vis_fn is not None else _multitask_vis_fn
        self.rgb_to_bgr = rgb_to_bgr
        self.mean = mean
        self.std = std
        self._vis_count = 0
        self.dataset_meatinfo = None

    def before_train(self, runner: Runner) -> None:
        """Create output directory before training starts."""
        if not self.enabled:
            return
        # Support relative paths (relative to runner.work_dir)
        if not osp.isabs(self.out_dir):
            out_dir = osp.join(runner.work_dir, runner._timestamp,self.out_dir)
        else:
            out_dir = self.out_dir
        self.out_dir = out_dir
        mkdir_or_exist(self.out_dir)
        print_log(
            f'[CheckAnnBeforeIterHook] Visualized annotations will be '
            f'saved to: {self.out_dir}, max samples: {self.max_vis_samples}',
            logger='current')
        # init metainfo
        self.dataset_meatinfo = getattr(runner.train_dataloader.dataset, 'metainfo', None)

    def before_train_iter(self,
                          runner: Runner,
                          batch_idx: int,
                          data_batch: dict) -> None:
        """Visualize annotations on images from the current data batch.

        Args:
            runner (Runner): The runner of the training process.
            batch_idx (int): The index of the current batch.
            data_batch (dict): Data from dataloader containing
                ``inputs`` and ``data_samples``.
        """
        if not self.enabled:
            return
        if self._vis_count >= self.max_vis_samples:
            return
        if batch_idx % self.interval != 0:
            return

        data_samples = data_batch.get('data_samples', [])
        inputs = data_batch.get('inputs', None)
        if inputs is None or len(data_samples) == 0:
            return

        # Handle different input formats
        if isinstance(inputs, dict):
            imgs = inputs.get('img', inputs.get('imgs', None))
        elif isinstance(inputs, torch.Tensor):
            imgs = inputs
        elif isinstance(inputs, list):
            imgs = inputs if len(inputs) > 0 else None
        else:
            imgs = None

        if imgs is None:
            return

        batch_size = len(data_samples)
        for idx in range(batch_size):
            if self._vis_count >= self.max_vis_samples:
                break

            data_sample = data_samples[idx]
            img_tensor = imgs[idx]

            try:
                # Denormalize image tensor to uint8 for visualization
                img = _denorm_image(img_tensor, data_sample,
                                    mean=self.mean, std=self.std)
                if self.rgb_to_bgr:
                    # _denorm_image already converts RGB->BGR for cv2 compat.
                    # If caller wants RGB, flip back.
                    img = img[:, :, ::-1]

                # Build output filename from img_path basename
                img_path = getattr(data_sample, 'img_path', None)
                if img_path is None:
                    img_path = (data_sample.metainfo or {}).get('img_path', None)
                if img_path is not None:
                    fname = f'iter{runner.iter}_{osp.basename(img_path)}'
                else:
                    fname = (f'step_{runner.iter:06d}_'
                             f'batch_{batch_idx:04d}_sample_{idx:02d}.jpg')
                out_file = osp.join(self.out_dir, fname)

                # Call visualization function
                self.vis_fn(img, data_sample, out_file, dataset_meatinfo=self.dataset_meatinfo)
                self._vis_count += 1

            except Exception as e:
                print_log(
                    f'[CheckAnnBeforeIterHook] Failed to visualize sample '
                    f'step={runner.iter}, batch={batch_idx}, sample={idx}: '
                    f'{e}',
                    logger='current',
                    level='WARNING')

    @property
    def vis_count(self) -> int:
        """int: Number of samples visualized so far."""
        return self._vis_count