'''
@Author       : gongzhang4
@Date         : 2025-11-06 16:02:00
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-07 14:42:35
@FilePath     : dinov3.py
@Description  : 实现dinov3模型
'''

import torch.nn as nn
import torch
from mmengine.model import BaseModule

from visclassforge.registry import MODELS


@MODELS.register_module()
class DinoV3Model(BaseModule):
    """DINOv3 特征 backbone，实例化时才加载权重。"""

    def __init__(self,
                 model_name='facebook/dinov3-vitb16-pretrain-lvd1689m',
                 embedding_dim=128,
                 hidden_dim=512,
                 feature_dim=None,
                 feature_mode='cls',
                 freeze=True,
                 train_last_blocks=0,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        from transformers import AutoModel

        self.base_model = AutoModel.from_pretrained(model_name)
        self.feature_mode = feature_mode
        self.num_register_tokens = getattr(self.base_model.config,
                                           'num_register_tokens', 0)
        if not isinstance(self.num_register_tokens, int):
            self.num_register_tokens = 0
        if self.feature_mode not in ('cls', 'patch_mean', 'cls_patch_mean'):
            raise ValueError(
                'feature_mode must be one of "cls", "patch_mean", or '
                f'"cls_patch_mean", but got {self.feature_mode!r}')
        input_dim = feature_dim or self.base_model.config.hidden_size
        if self.feature_mode == 'cls_patch_mean':
            input_dim *= 2
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim))
        if freeze:
            self.freeze_backbone()
        if train_last_blocks > 0:
            self.unfreeze_last_blocks(train_last_blocks)

    def freeze_backbone(self):
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False

    def unfreeze_last_blocks(self, num_blocks):
        if hasattr(self.base_model, 'layer'):
            layers = self.base_model.layer
        elif hasattr(self.base_model, 'layers'):
            layers = self.base_model.layers
        elif hasattr(self.base_model, 'encoder') and hasattr(
                self.base_model.encoder, 'layer'):
            layers = self.base_model.encoder.layer
        elif hasattr(self.base_model, 'encoder') and hasattr(
                self.base_model.encoder, 'layers'):
            layers = self.base_model.encoder.layers
        else:
            raise RuntimeError(
                'Cannot find base_model.layer, base_model.layers, '
                'base_model.encoder.layer, or base_model.encoder.layers '
                'to unfreeze.')

        for block in layers[-num_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        for name, parameter in self.base_model.named_parameters():
            lowered_name = name.lower()
            if 'norm' in lowered_name or 'layernorm' in lowered_name:
                parameter.requires_grad = True

    def is_backbone_frozen(self):
        return not any(parameter.requires_grad
                       for parameter in self.base_model.parameters())

    def forward(self, images):
        if self.is_backbone_frozen():
            with torch.no_grad():
                outputs = self.base_model(pixel_values=images)
        else:
            outputs = self.base_model(pixel_values=images)
        hidden_state = outputs.last_hidden_state
        cls_feature = hidden_state[:, 0, :]
        patch_feature = hidden_state[:,
                                     1 + self.num_register_tokens:, :].mean(
                                         dim=1)
        if self.feature_mode == 'cls':
            image_feature = cls_feature
        elif self.feature_mode == 'patch_mean':
            image_feature = patch_feature
        else:
            image_feature = torch.cat([cls_feature, patch_feature], dim=1)
        return self.projection(image_feature)
