'''
@Author       : gongzhang4
@Date         : 2025-11-21 11:38:10
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-24 11:13:25
@FilePath     : Wire_model.py
@Description  :
'''

import torch
from mmengine.model import BaseModel
from mmengine.runner.checkpoint import load_checkpoint
from .backbones import ConvNeXtModel
from mmengine_template.registry import MODELS
from torch import nn


@MODELS.register_module()
class WireModel(BaseModel):
    def __init__(self, backbone_cfg, loss_cfg=None, init_cfg=None):
        super().__init__(init_cfg)
        self.backbone = ConvNeXtModel(**backbone_cfg)
        # 二值交叉熵损失函数
        self.loss_fn = nn.BCEWithLogitsLoss(loss_cfg)

    def forward(self, inputs, data_samples=None, mode='loss'):
        if mode == 'loss':
            logits = self.backbone(inputs)
            loss = self.loss_fn(logits.squeeze(1), data_samples['label'].float())
            return {'loss': loss}
        elif mode == 'predict':
            logits = self.backbone(inputs)
            data_samples['logits'] = logits
            data_samples['pred_score'] = torch.sigmoid(logits)
            return [data_samples]
