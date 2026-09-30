# ------------------------------------------------------------------------
# PETR 多视图图像变换（mmdet3d 1.x 移植版）
# 移植自旧版 projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py：
#   - PadMultiViewImage                 （按 size/size_divisor 填充多视图）
#   - NormalizeMultiviewImage           （多视图归一化）
#   - PhotoMetricDistortionMultiViewImage （光度扰动）
# 注意：ResizeCropFlipImage / GlobalRotScaleTransImage 已在 transforms_3d.py 移植。
# 均按 1.x 风格：BaseTransform + transform() + TRANSFORMS 注册。
# ------------------------------------------------------------------------
import numpy as np

from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PadMultiViewImage(BaseTransform):
    """Pad the multi-view image.

    与 0.x 一致：对 results['img']（多视图图像列表）逐一填充，
    并更新 img_shape / pad_shape 等键。
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        import mmcv
        if self.size is not None:
            padded_img = [
                mmcv.impad(img, shape=self.size, pad_val=self.pad_val)
                for img in results['img']
            ]
        elif self.size_divisor is not None:
            padded_img = [
                mmcv.impad_to_multiple(
                    img, self.size_divisor, pad_val=self.pad_val)
                for img in results['img']
            ]
        results['img_shape'] = [img.shape for img in results['img']]
        results['img'] = padded_img
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor

    def transform(self, results):
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@TRANSFORMS.register_module()
class NormalizeMultiviewImage(BaseTransform):
    """Normalize the image."""

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def transform(self, results):
        import mmcv
        results['img'] = [
            mmcv.imnormalize(img, self.mean, self.std, self.to_rgb)
            for img in results['img']
        ]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@TRANSFORMS.register_module()
class PhotoMetricDistortionMultiViewImage(BaseTransform):
    """Apply photometric distortion to image sequentially.

    Every transformation is applied with a probability of 0.5.
    """

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def transform(self, results):
        import mmcv
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            # random brightness
            if np.random.randint(2):
                delta = np.random.uniform(-self.brightness_delta,
                                          self.brightness_delta)
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = np.random.randint(2)
            if mode == 1:
                if np.random.randint(2):
                    alpha = np.random.uniform(self.contrast_lower,
                                              self.contrast_upper)
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if np.random.randint(2):
                img[..., 1] *= np.random.uniform(self.saturation_lower,
                                                 self.saturation_upper)

            # random hue
            if np.random.randint(2):
                img[..., 0] += np.random.uniform(-self.hue_delta,
                                                 self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if np.random.randint(2):
                    alpha = np.random.uniform(self.contrast_lower,
                                              self.contrast_upper)
                    img *= alpha

            # randomly swap channels
            if np.random.randint(2):
                img = img[..., np.random.permutation(3)]
            new_imgs.append(img)
        results['img'] = new_imgs
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str


@TRANSFORMS.register_module()
class ResizeMultiViewImage(BaseTransform):
    """Resize multi-view images and synchronously scale camera intrinsics.

    移植自旧版 ResizeCropFlipImage 的 resize 部分，但保持 1.x 简洁：
      - 将 results['img']（逐视图 list，每个 (H,W,C)）统一缩放到目标尺寸；
      - 同步缩放 results['cam2img'] 内参（cam2img[0] 乘 sf_x、[1] 乘 sf_y），
        保证后续 add_lidar2img 算出的投影矩阵与缩放后图像一致；
      - img_shape / ori_shape / scale_factor 保持单值（tuple），避免下游
        list-vs-tuple 兼容问题。

    Args:
        size (tuple): 目标 (W, H)。
        keep_ratio (bool): 是否保持宽高比（True 时在 size 框内等比缩放）。
    """

    def __init__(self, size=(800, 320), keep_ratio=False):
        self.size = tuple(size)
        self.keep_ratio = keep_ratio

    def transform(self, results):
        import mmcv
        imgs = results['img']
        if not isinstance(imgs, list):
            imgs = [imgs]
        h, w = imgs[0].shape[:2]
        if self.keep_ratio:
            sf = min(self.size[0] / w, self.size[1] / h)
            nw, nh = int(round(w * sf)), int(round(h * sf))
        else:
            nw, nh = self.size
        new_imgs = [mmcv.imresize(img, (nw, nh)) for img in imgs]
        sf_x, sf_y = nw / w, nh / h
        # 同步缩放相机内参（每视图）
        for c2i in results.get('cam2img', []):
            c2i = np.asarray(c2i, dtype=np.float32)
            c2i[0] *= sf_x
            c2i[1] *= sf_y
        results['img'] = new_imgs
        results['img_shape'] = (nh, nw)
        results['ori_shape'] = (h, w)
        results['scale_factor'] = np.array([sf_x, sf_y, sf_x, sf_y],
                                           dtype=np.float32)
        results['keep_ratio'] = self.keep_ratio
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, keep_ratio={self.keep_ratio})'
        return repr_str
