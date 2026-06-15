'''
@Author       : gongzhang4
@Date         : 2025-11-06 16:02:00
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-07 14:42:35
@FilePath     : dinov3.py
@Description  : 实现dinov3模型
'''

import torch.nn as nn
from mmengine.model import BaseModule

from mmengine_template.registry import MODELS


@MODELS.register_module()
class DinoV3Model(BaseModule):
    """DINOv3 特征 backbone，实例化时才加载权重。"""

    def __init__(self,
                 model_name='facebook/dinov3-vitb16-pretrain-lvd1689m',
                 embedding_dim=128,
                 feature_dim=None,
                 freeze=True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        from transformers import AutoModel

        self.base_model = AutoModel.from_pretrained(model_name)
        input_dim = feature_dim or self.base_model.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim), nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim))
        if freeze:
            for parameter in self.base_model.parameters():
                parameter.requires_grad = False

    def forward(self, images):
        outputs = self.base_model(pixel_values=images)
        cls_feature = outputs.last_hidden_state[:, 0]
        return self.projection(cls_feature)
