'''
@Author       : gongzhang4
@Date         : 2025-11-17 10:39:11
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-17 10:41:15
@FilePath     : Arcface.py
@Description  : Arcface loss
'''

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(self, num_classes, embedding_size, margin=0.5, scale=64.0):
        super().__init__()
        self.num_classes = num_classes  # 类别数（如48）
        self.embedding_size = embedding_size  # 特征维度（如512）
        self.margin = margin  # 角度边际（弧度，通常0.5对应~28.6度）
        self.scale = scale  # 缩放因子

        # 类别权重矩阵（需归一化）
        self.weight = nn.Parameter(torch.Tensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)  # 初始化权重

    def forward(self, features, labels):
        """
        Args:
            features: 归一化后的特征向量，shape=(batch_size, embedding_size)
            labels: 标签，shape=(batch_size,)
        """
        # 1. 权重归一化
        weight_norm = F.normalize(self.weight, p=2, dim=1)  # (num_classes, embedding_size)

        # 2. 计算特征与权重的余弦相似度（即cosθ）
        cos_theta = torch.matmul(features, weight_norm.t())  # (batch_size, num_classes)

        # 3. 计算目标类别（labels）的cos(θ + m)
        # 提取目标类别的cosθ
        batch_size = features.size(0)
        target_cos = cos_theta[torch.arange(batch_size), labels].view(-1, 1)  # (batch_size, 1)

        # 计算sinθ（因θ∈[0,π]，sinθ=√(1 - cos²θ)）
        sin_theta = torch.sqrt(1.0 - torch.pow(target_cos, 2))  # (batch_size, 1)

        # 计算cos(θ + m) = cosθ*cosm - sinθ*sinm
        cos_theta_m = target_cos * torch.cos(torch.tensor(self.margin)) - sin_theta * torch.sin(
            torch.tensor(self.margin)
        )  # (batch_size, 1)

        # 4. 构造新的logits：目标类别用cos(θ + m)，其他类别保持cosθ
        # 用mask将目标类别的cosθ替换为cos(θ + m)
        mask = torch.zeros_like(cos_theta)
        mask[torch.arange(batch_size), labels] = 1.0  # 目标类别位置置1
        logits = (mask * cos_theta_m) + ((1.0 - mask) * cos_theta)  # (batch_size, num_classes)

        # 5. 缩放logits（乘scale）
        logits = logits * self.scale

        # 6. 计算交叉熵损失
        return F.cross_entropy(logits, labels)
