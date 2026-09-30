# ------------------------------------------------------------------------
# BEVOCC 数据管线变换（单目，粗略版）
#   - LoadBEVOCCImage       : 读取单目图像（(H,W,3) numpy）
#   - ResizeBEVOCC          : 缩放到 (W,H)，同步缩放相机内参
#   - LoadBEVOCCAnnotations : 读取/生成图像分割 GT 与 BEV OCC GT
#   - PackBEVOCCInputs      : 打包 img 与两个 GT 到 Det3DDataSample
#
# 注意：图像语义分割输出要求严格等于输入 1/4（H/4 x W/4），因此
#   ResizeBEVOCC 默认 keep_ratio=False（固定拉伸到目标尺寸，无 pad），
#   保证 seg GT 尺寸与模型输出一致（后续如需保比可改 keep_ratio + pad 方案）。
# ------------------------------------------------------------------------
import os.path as osp

import numpy as np
import torch

from mmcv.transforms import BaseTransform
from mmdet3d.datasets.transforms import Pack3DDetInputs
from mmdet3d.registry import TRANSFORMS

from .bev_classes import map_bev_labels


@TRANSFORMS.register_module()
class LoadBEVOCCImage(BaseTransform):
    """读取单目图像。results['img'] = (H, W, 3) numpy。"""

    def transform(self, results):
        import mmcv
        img = mmcv.imread(results['img_path'])
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results


@TRANSFORMS.register_module()
class ResizeBEVOCC(BaseTransform):
    """缩放到目标 (W, H)，同步缩放相机内参。

    Args:
        size (tuple): 目标 (W, H)。
        keep_ratio (bool): 是否保持宽高比（默认 False，固定拉伸，保证
            图像分割输出 = 输入 1/4 且无 pad 歧义）。
    """

    def __init__(self, size=(640, 384), keep_ratio=False):
        self.size = tuple(size)
        self.keep_ratio = keep_ratio

    def transform(self, results):
        import mmcv
        img = results['img']
        h, w = img.shape[:2]
        if self.keep_ratio:
            sf = min(self.size[0] / w, self.size[1] / h)
            nw, nh = int(round(w * sf)), int(round(h * sf))
        else:
            nw, nh = self.size
        results['img'] = mmcv.imresize(img, (nw, nh))
        sf_x, sf_y = nw / w, nh / h
        # 同步缩放相机内参。⚠️ 必须写回原列表：np.asarray(c2i, dtype=float32)
        # 在 dtype 变化时会产生副本，只改 c2i 不会影响 results['cam2img']。
        for idx, c2i in enumerate(results.get('cam2img', [])):
            c2i = np.asarray(c2i, dtype=np.float32).copy()
            c2i[0] *= sf_x
            c2i[1] *= sf_y
            results['cam2img'][idx] = c2i
        results['img_shape'] = (nh, nw)
        results['scale_factor'] = np.array([sf_x, sf_y, sf_x, sf_y],
                                           dtype=np.float32)
        return results


@TRANSFORMS.register_module()
class LoadBEVOCCAnnotations(BaseTransform):
    """加载 BEV OCC GT，并做类别缩减映射（empty->floor、ceiling->wall）。

    Args:
        bev_map_size (tuple): BEV OCC GT 尺寸 (W, H)，默认 (64, 64)。
        unknown_to (int): unknown(255) 的目标 id。默认 255（保持 ignore）；
            传 10 时把 unknown 作为可学习类别（参与损失/评测）。
        支持 GT 来源：
            - results['bev_occ_path']（路径，读文件，原始 12 类 PNG/npy）
            - results['bev_occ']（已在 dict 中的 ndarray，原始 12 类）
    加载后统一 map_bev_labels 映射为缩减后类别（floor=index 0）。
    """

    def __init__(self, bev_map_size=(64, 64), unknown_to=255):
        self.bev_map_size = tuple(bev_map_size)
        self.unknown_to = unknown_to

    def transform(self, results):
        import cv2
        if 'bev_occ_path' in results:
            path = results['bev_occ_path']
            ext = osp.splitext(path)[1].lower()
            if ext in ('.npy', '.npz'):
                occ = np.load(path)
                if isinstance(occ, np.lib.npyio.NpzFile):
                    occ = occ['arr_0']
            else:
                # PNG / 其他图像格式（OccScanNet BEV OCC v2 用 64x64 PNG）
                occ = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            occ = cv2.resize(occ.astype(np.uint8), self.bev_map_size,
                             interpolation=cv2.INTER_NEAREST)
            # 类别缩减：empty(0)/floor(2)->floor(0)，ceiling(1)/wall(3)->wall(1)
            results['bev_occ'] = map_bev_labels(occ, self.unknown_to)
        elif 'bev_occ' in results:
            occ = np.asarray(results['bev_occ'])
            occ = cv2.resize(occ.astype(np.uint8), self.bev_map_size,
                             interpolation=cv2.INTER_NEAREST)
            results['bev_occ'] = map_bev_labels(occ, self.unknown_to)
        return results


@TRANSFORMS.register_module()
class PackBEVOCCInputs(Pack3DDetInputs):
    """在 Pack3DDetInputs 基础上把 bev_occ GT 装入 data_samples。"""

    def pack_single_results(self, results):
        gt_keys = {}
        for k in ('bev_occ',):
            if k in results:
                gt_keys[k] = results.pop(k)
        packed = super().pack_single_results(results)
        for k, v in gt_keys.items():
            arr = np.ascontiguousarray(np.asarray(v, dtype=np.int64))
            setattr(packed['data_samples'], k, torch.from_numpy(arr))
        return packed
