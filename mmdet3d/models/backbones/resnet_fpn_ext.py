from torch.nn.modules.batchnorm import _BatchNorm
from mmdet.models.backbones import ResNet
from mmdet.models.necks.fpn import FPN
from mmdet.models.backbones import MobileNetV2
from mmdet3d.registry import MODELS

@MODELS.register_module()
class ResNetExt(ResNet):
    def __init__(self, *args, frozen=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen = frozen
        if self.frozen:
            for param in self.parameters():
                param.requires_grad_(False)

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization
        layers and all parameters frozen when ``frozen=True``."""
        super().train(mode)
        if self.frozen and mode:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class FPNExt(FPN):
    def __init__(self, *args, frozen=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen = frozen
        if self.frozen:
            for param in self.parameters():
                param.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen and mode:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

@MODELS.register_module()
class MobileNetV2Ext(MobileNetV2):
    def __init__(self, *args, frozen=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen = frozen
        if self.frozen:
            for param in self.parameters():
                param.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen and mode:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()