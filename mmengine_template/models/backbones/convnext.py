import torch.nn as nn
from mmengine.model import BaseModule
from torchvision.models import (ConvNeXt_Base_Weights,
                                ConvNeXt_Small_Weights, convnext_base,
                                convnext_small)

from mmengine_template.registry import MODELS

_ARCHITECTURES = {
    'small': (convnext_small, ConvNeXt_Small_Weights),
    'base': (convnext_base, ConvNeXt_Base_Weights),
}


def _build_convnext(arch, pretrained):
    if arch not in _ARCHITECTURES:
        raise ValueError(f'不支持的 ConvNeXt 架构: {arch}')
    build_fn, weights_enum = _ARCHITECTURES[arch]
    weights = weights_enum.IMAGENET1K_V1 if pretrained else None
    return build_fn(weights=weights)


@MODELS.register_module()
class ConvNeXtModel(BaseModule):
    """输出分类 logits 的 ConvNeXt backbone。"""

    def __init__(self,
                 arch='small',
                 pretrained=True,
                 num_classes=1,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.backbone = _build_convnext(arch, pretrained)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


@MODELS.register_module()
class ConvNeXtFeatureExtractor(BaseModule):
    """输出 embedding 的 ConvNeXt backbone。"""

    def __init__(self,
                 arch='base',
                 pretrained=True,
                 embedding_dim=128,
                 hidden_dim=1024,
                 freeze_base=False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.base_model = _build_convnext(arch, pretrained)
        in_features = self.base_model.classifier[2].in_features
        self.base_model.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, hidden_dim), nn.GELU(),
            nn.BatchNorm1d(hidden_dim), nn.Dropout(0.5),
            nn.Linear(hidden_dim, embedding_dim), nn.LayerNorm(embedding_dim))
        if freeze_base:
            for parameter in self.base_model.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        return self.embedding_head(self.base_model(x))
