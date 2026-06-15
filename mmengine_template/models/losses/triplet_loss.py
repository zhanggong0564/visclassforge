import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    """三元组损失实现"""
    
    def __init__(self, margin=0.5, distance_type='euclidean'):
        super().__init__()
        self.margin = margin
        self.distance_type = distance_type
        
        if distance_type == 'euclidean':
            self.distance_func = self._euclidean_distance
        elif distance_type == 'cosine':
            self.distance_func = self._cosine_distance
        else:
            raise ValueError(f"不支持的距离类型: {distance_type}")

    def _euclidean_distance(self, x1, x2):
        """计算欧氏距离"""
        return torch.norm(x1 - x2, p=2, dim=1)
    
    def _cosine_distance(self, x1, x2):
        """计算余弦距离 (1 - 余弦相似度)"""
        return 1 - torch.nn.functional.cosine_similarity(x1, x2, dim=1)

    def forward(self, anchor, positive, negative):
        """
        计算三元组损失
        
        参数:
            anchor: 锚点嵌入向量，形状 [N, D]
            positive: 正样本嵌入向量，形状 [N, D]
            negative: 负样本嵌入向量，形状 [N, D]
        """
        pos_dist = self.distance_func(F.normalize(anchor, p=2, dim=1), F.normalize(positive, p=2, dim=1))
        neg_dist = self.distance_func(F.normalize(anchor, p=2, dim=1), F.normalize(negative, p=2, dim=1))
        
        # 三元组损失公式
        loss = torch.mean(torch.max(pos_dist - neg_dist + self.margin, torch.zeros_like(pos_dist)))
        return loss
