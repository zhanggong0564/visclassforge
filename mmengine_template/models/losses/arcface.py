'''
@Author       : gongzhang4
@Date         : 2025-11-17 10:39:11
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-17 10:41:15
@FilePath     : Arcface.py
@Description  : Arcface loss
'''

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(self,
                 num_classes,
                 embedding_size,
                 margin=0.5,
                 scale=64.0,
                 easy_margin=False):
        super().__init__()
        self.num_classes = num_classes  # 类别数（如48）
        self.embedding_size = embedding_size  # 特征维度（如512）
        self.margin = margin  # 角度边际（弧度，通常0.5对应~28.6度）
        self.scale = scale  # 缩放因子
        self.easy_margin = easy_margin

        # 类别权重矩阵（需归一化）
        self.weight = nn.Parameter(torch.Tensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)  # 初始化权重

        self.register_buffer('cos_m', torch.tensor(math.cos(margin)))
        self.register_buffer('sin_m', torch.tensor(math.sin(margin)))
        self.register_buffer('th', torch.tensor(math.cos(math.pi - margin)))
        self.register_buffer(
            'mm', torch.tensor(math.sin(math.pi - margin) * margin))

    def forward(self, features, labels):
        """
        Args:
            features: 归一化后的特征向量，shape=(batch_size, embedding_size)
            labels: 标签，shape=(batch_size,)
        """
        # 1. 权重归一化
        weight_norm = F.normalize(self.weight, p=2, dim=1)  # (num_classes, embedding_size)

        # 2. 计算特征与权重的余弦相似度（即cosθ）
        cos_theta = torch.matmul(features, weight_norm.t()).clamp(-1.0, 1.0)
        sin_theta = torch.sqrt((1.0 - cos_theta.pow(2)).clamp(min=0.0))
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m

        if self.easy_margin:
            cos_theta_m = torch.where(cos_theta > 0, cos_theta_m, cos_theta)
        else:
            cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m,
                                      cos_theta - self.mm)

        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta

        # 5. 缩放logits（乘scale）
        logits = logits * self.scale

        # 6. 计算交叉熵损失
        return F.cross_entropy(logits, labels)
