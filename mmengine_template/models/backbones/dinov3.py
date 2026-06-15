'''
@Author       : gongzhang4
@Date         : 2025-11-06 16:02:00
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-07 14:42:35
@FilePath     : dinov3.py
@Description  : 实现dinov3模型
'''

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel

model_name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(model_name)
base_model = AutoModel.from_pretrained(model_name)


class DinoV3Model(nn.Module):
    def __init__(self, base_model, feature_dim=768, proj_dim=128):
        super().__init__()
        self.base_model = base_model
        # 投影头：将 DINOv3 的 768 维特征压缩到 128 维（适合人脸特征）
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),  # 稳定训练
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        # 冻结 DINOv3 模型的参数（可选）
        for param in self.base_model.parameters():
            param.requires_grad = False

    def forward(self, images):
        # 提取 DINOv3 的 [CLS] 特征
        outputs = self.base_model(images)
        cls_feat = outputs.last_hidden_state[:, 0, :]  # [batch_size, 768]
        # 投影到低维并归一化（确保距离计算有效）
        proj_feat = self.projection(cls_feat)
        return nn.functional.normalize(proj_feat, p=2, dim=1)  # L2 归一化


if __name__ == '__main__':

    # 初始化模型
    model = DinoV3Model(base_model)
