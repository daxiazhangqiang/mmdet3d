# ------------------------------------------------------------------------
# SUN RGB-D 语义分割数据管线（mmseg 风格顺序）
#   LoadRGBImage -> LoadSegAnnotations(读+37->14 映射) -> ResizeSeg(图+标签同步)
#   -> PackRGBSegInputs
#
# 说明：
#   - 先加载原尺寸 seg 再做同步 resize，保证语义标签与图像严格对齐。
#   - ResizeSeg 默认 keep_ratio=False（固定拉伸到 (W,H)），这样模型输出
#     (H/4 x W/4) 与标签严格 1/4 对应、无 pad 歧义；keep_ratio=True 时
#     对标签做 ignore_index 填充，保证 pad 区不参与 loss。
# ------------------------------------------------------------------------
import numpy as np
import torch

from mmcv.transforms import BaseTransform
from mmdet3d.datasets.transforms import Pack3DDetInputs
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadRGBImage(BaseTransform):
    """读取单目 RGB 图像。results['img'] = (H, W, 3) BGR numpy。"""

    def transform(self, results):
        import mmcv
        img = mmcv.imread(results['img_path'])
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results


@TRANSFORMS.register_module()
class LoadSegAnnotations(BaseTransform):
    """读取 37 类分割 PNG，映射到训练类别（保留原尺寸）。

    原始 0 / 未映射 id -> ignore_index（默认 255）。
    缩放/缩放对齐由 ResizeSeg 统一处理（保证与图像同步）。
    结果存到 results['seg_map']（int64，原尺寸）。

    Args:
        ignore_index (int): 忽略类别，默认 255。
    """

    def __init__(self, ignore_index=255):
        self.ignore_index = ignore_index

    def _apply_mapping(self, seg, mapping):
        """用查找表把原始类别映射到训练类别（0-based），未映射 -> ignore。"""
        lut = np.full(256, self.ignore_index, dtype=np.int64)
        for raw_id, new_id in mapping.items():
            if new_id is not None and new_id >= 0:
                lut[int(raw_id) % 256] = int(new_id)
        return lut[seg]

    def transform(self, results):
        import cv2
        seg = cv2.imread(results['seg_path'], cv2.IMREAD_UNCHANGED)
        if seg is None:
            raise FileNotFoundError(f'无法读取分割标注: {results["seg_path"]}')
        mapping = results.get('seg_class_mapping')
        if mapping is not None:
            # 数据集映射表目标值是"旧 11 类(含 hanging=4)"编号，这里统一重映射为
            # 静态 10 类(0~9)：hanging/person -> others(9)，5..10 左移。
            # COCO dynamic(0~3) 不受影响。
            from .dataset import _map_static11_to_10
            mapping = _map_static11_to_10(mapping)
            seg = self._apply_mapping(seg, mapping)
        else:
            seg = seg.astype(np.int64)
            seg[seg == 0] = self.ignore_index
        results['seg_map'] = seg.astype(np.int64)
        results['seg_map_shape'] = seg.shape[:2]
        return results


@TRANSFORMS.register_module()
class ResizeSeg(BaseTransform):
    """同步缩放图像与分割标签（keep_ratio 时保比缩放 + pad）。

    缩放后分割 GT 再缩放到 seg_map_size（模型输出 1/4 尺寸），
    保证与模型 stride 4 输出严格对应。

    Args:
        size (tuple): 目标 (W, H)，默认 (640, 384)。
        keep_ratio (bool): 默认 False（固定拉伸）。True 时保比缩放并把图像
            pad 到 size（pad_val=0）、分割 pad 为 ignore_index。
        seg_map_size (tuple): 最终分割 GT 尺寸 (W, H)，默认 (160, 96)。
        ignore_index (int): 分割 pad 值，默认 255。
    """

    def __init__(self,
                 size=(640, 384),
                 keep_ratio=False,
                 seg_map_size=(160, 96),
                 ignore_index=255):
        self.size = tuple(size)
        self.keep_ratio = keep_ratio
        self.seg_map_size = tuple(seg_map_size)
        self.ignore_index = ignore_index

    def transform(self, results):
        import cv2
        import mmcv
        img = results['img']
        seg = results['seg_map']
        h, w = img.shape[:2]
        if self.keep_ratio:
            sf = min(self.size[0] / w, self.size[1] / h)
            nw, nh = int(round(w * sf)), int(round(h * sf))
            img = mmcv.imresize(img, (nw, nh))
            img = mmcv.impad(img, shape=(self.size[1], self.size[0]),
                             pad_val=0)
            seg = cv2.resize(seg.astype(np.uint8), (nw, nh),
                             interpolation=cv2.INTER_NEAREST)
            seg = cv2.copyMakeBorder(seg, 0, self.size[1] - nh, 0,
                                     self.size[0] - nw, cv2.BORDER_CONSTANT,
                                     value=self.ignore_index)
        else:
            img = mmcv.imresize(img, self.size)
            seg = cv2.resize(seg.astype(np.uint8), self.size,
                             interpolation=cv2.INTER_NEAREST)
        # 缩放到模型输出 1/4 尺寸
        seg = cv2.resize(seg, self.seg_map_size,
                         interpolation=cv2.INTER_NEAREST)
        results['img'] = img
        results['seg_map'] = seg.astype(np.int64)
        results['img_shape'] = img.shape[:2]
        results['scale_factor'] = np.array(
            [self.size[0] / w, self.size[1] / h] * 2, dtype=np.float32)
        return results


@TRANSFORMS.register_module()
class RandomFlipSeg(BaseTransform):
    """随机翻转：同步翻转图像与分割标签（seg_map）。

    放在 ResizeSeg 之后、PackRGBSegInputs 之前。翻转时把 results['img']
    (H,W,3) 与 results['seg_map'] (H',W') 一起翻转（默认水平 flip，即
    左右镜像），保证像素级真值与输入严格对齐；同时写入 results['flip'] /
    'flip_direction' 供 meta 使用。翻转不改尺寸，img_shape/ori_shape/
    scale_factor 均无需更新。

    Args:
        prob (float): 翻转概率，默认 0.5。
        direction (str): 'horizontal'（默认，水平翻转）或 'vertical'。
    """

    def __init__(self, prob=0.5, direction='horizontal'):
        assert direction in ('horizontal', 'vertical')
        assert 0.0 <= prob <= 1.0
        self.prob = prob
        self.direction = direction

    def transform(self, results):
        flip = bool(np.random.random() < self.prob)
        results['flip'] = flip
        results['flip_direction'] = self.direction if flip else None
        if not flip:
            return results
        axis = 1 if self.direction == 'horizontal' else 0
        results['img'] = np.ascontiguousarray(
            np.flip(results['img'], axis=axis))
        if 'seg_map' in results:
            results['seg_map'] = np.ascontiguousarray(
                np.flip(results['seg_map'], axis=axis))
        return results


@TRANSFORMS.register_module()
class PackRGBSegInputs(Pack3DDetInputs):
    """在 Pack3DDetInputs 基础上把 seg_map 装入 data_samples.gt_seg_map。"""

    def pack_single_results(self, results):
        gt_keys = {}
        if 'seg_map' in results:
            gt_keys['gt_seg_map'] = results.pop('seg_map')
        packed = super().pack_single_results(results)
        for k, v in gt_keys.items():
            arr = np.ascontiguousarray(np.asarray(v, dtype=np.int64))
            setattr(packed['data_samples'], k, torch.from_numpy(arr))
        return packed


@TRANSFORMS.register_module()
class ColorJitterSeg(BaseTransform):
    """训练期颜色抖动（photometric）：只作用于图像 results['img']，不改 seg_map。

    与 RandomFlipSeg 一样放在 ResizeSeg 之后、PackRGBSegInputs 之前。参数为各
    项强度，实现上每项随机在 [-x, x] 范围采样：
      - brightness: 乘性亮度（1±x）
      - contrast:   绕均值对比度（1±x）
      - saturation: BGR->HSV 后 S 通道乘（1±x）
      - hue:        BGR->HSV 后 H 通道偏移 ±x*180（OpenCV H 域 0~180）
    仅随机颜色变化，不影响几何/语义标签对齐。

    Args:
        brightness (float): 默认 0.3。
        contrast (float): 默认 0.3。
        saturation (float): 默认 0.3。
        hue (float): 默认 0.03（≈±5.4° 色相偏移）。
    """

    def __init__(self,
                 brightness=0.3,
                 contrast=0.3,
                 saturation=0.3,
                 hue=0.03):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)

    def transform(self, results):
        import cv2
        img = results['img']
        if img is None:
            return results
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        b = 1.0 + float(np.random.uniform(-self.brightness, self.brightness))
        c = 1.0 + float(np.random.uniform(-self.contrast, self.contrast))
        s = 1.0 + float(np.random.uniform(-self.saturation, self.saturation))
        h = float(np.random.uniform(-self.hue, self.hue)) * 180.0  # OpenCV H 域

        f = img.astype(np.float32)
        f *= b
        mean = float(f.mean())
        f = (f - mean) * c + mean
        hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8),
                           cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + h) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * s, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        results['img'] = np.ascontiguousarray(out)
        return results


@TRANSFORMS.register_module()
class RandomGaussianBlur(BaseTransform):
    """概率性高斯模糊（只作用于图像 results['img']，不影响 GT/几何）。

    对 (H,W,3) BGR 图做 cv2.GaussianBlur。sigma 可固定或给 (min,max) 随机范围，
    核大小按 sigma 推导（奇数、>=3）。与 ColorJitterSeg 一样放在 Pack 之前。

    Args:
        prob (float): 应用概率，默认 0.3。
        sigma (float 或 tuple): 固定 sigma，或 (min,max) 每帧随机，默认 1.0。
    """

    def __init__(self, prob=0.3, sigma=1.0):
        self.prob = float(prob)
        if isinstance(sigma, (tuple, list)):
            self.sigma_min, self.sigma_max = float(sigma[0]), float(sigma[1])
        else:
            self.sigma_min = self.sigma_max = float(sigma)

    @staticmethod
    def _ksize(sigma):
        k = int(sigma * 6) // 2 * 2 + 1  # 奇数
        return max(3, k)

    def transform(self, results):
        import cv2
        if results.get('img') is None:
            return results
        if np.random.random() > self.prob:
            return results
        sigma = float(np.random.uniform(self.sigma_min, self.sigma_max))
        img = results['img']
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        k = self._ksize(sigma)
        results['img'] = cv2.GaussianBlur(img, (k, k), sigmaX=sigma)
        return results
