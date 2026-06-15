'''
@Author       : gongzhang4
@Date         : 2025-11-17 10:41:45
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-17 11:26:32
@FilePath     : ArcFaceModel.py
@Description  :
'''

import torch
from mmengine.model import BaseModel
from mmengine.runner.checkpoint import load_checkpoint
from .backbones import ConvNeXtFeatureExtractor
from .losses import ArcFaceLoss
from .task_modules import SemiHardTripletSelector, HardTripletSelector
from mmengine_template.registry import MODELS
from torch import nn


@MODELS.register_module()
class ArcFaceModel(BaseModel):
    def __init__(self, backbone_cfg, loss_cfg, init_cfg=None):
        super().__init__(init_cfg)
        self.backbone = ConvNeXtFeatureExtractor(**backbone_cfg)
        self.arcface_loss = ArcFaceLoss(**loss_cfg)

    def forward(self, inputs, data_samples=None, mode='loss'):
        if mode == 'loss':
            features = self.backbone(inputs)
            features = nn.functional.normalize(features, p=2, dim=1)
            loss = self.arcface_loss(features, data_samples['label'])
            return {'loss': loss}
        elif mode == 'predict':
            features = self.backbone(inputs)
            features = nn.functional.normalize(features, p=2, dim=1)  ###TODU 验证feature与上面的feature是否一致
            data_samples['embedding'] = features
            return [data_samples]
