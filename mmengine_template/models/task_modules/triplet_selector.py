import torch
import random
from collections import defaultdict


class SemiHardTripletSelector:
    """半难三元组选择器"""

    def __init__(self, margin=0.5, max_triplets=None):
        self.margin = margin
        self.max_triplets = max_triplets  # 限制三元组最大数量

    def __call__(self, embeddings, labels):
        """
        选择所有符合条件的半难三元组

        参数:
            embeddings: 嵌入向量，形状 [batch_size, embedding_dim]
            labels: 标签，形状 [batch_size]

        返回:
            三元组索引 (anchor_idx, positive_idx, negative_idx)
        """
        batch_size = embeddings.size(0)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        # sim_matirx = torch.matmul(embeddings, embeddings.t())

        distances = torch.cdist(embeddings, embeddings, p=2)

        # 计算所有样本对之间的欧氏距离平方
        # dot_product = torch.matmul(embeddings, embeddings.t())
        # square_norm = torch.diag(dot_product)
        # distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
        distances = torch.clamp(distances, min=0.0)

        # 创建标签掩码
        same_label_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).bool()
        same_label_mask.fill_diagonal_(False)  # 排除自身

        triplets = []

        # 遍历所有可能的锚点和正样本对
        for anchor_idx in range(batch_size):
            # 找到所有正样本
            positive_indices = torch.where(same_label_mask[anchor_idx])[0].tolist()

            if not positive_indices:
                continue

            # 对每个正样本，筛选负样本
            for positive_idx in positive_indices:
                pos_dist = distances[anchor_idx, positive_idx]

                # 负样本条件：不同标签且满足半难条件
                negative_mask = ~same_label_mask[anchor_idx]
                negative_mask[anchor_idx] = False
                neg_distances = distances[anchor_idx]
                semi_hard_mask = (neg_distances > pos_dist) & (neg_distances < (pos_dist + self.margin))
                valid_negative_mask = negative_mask & semi_hard_mask

                # 获取符合条件的负样本
                negative_indices = torch.where(valid_negative_mask)[0].tolist()
                if len(negative_indices) < batch_size // 4:
                    # 如果符合条件的三元组太少，放宽条件补充
                    hard_mask = neg_distances < pos_dist
                    valid_negative_mask = negative_mask & hard_mask
                    negative_indices = torch.where(valid_negative_mask)[0].tolist()
                if len(negative_indices) == 0:
                    # 如何三元组少，就选择距离最小的两个索引
                    negative_indices = torch.where(negative_mask)[0]
                    neg_distances = neg_distances[negative_indices]
                    min_indices = torch.argsort(neg_distances)[:2]
                    negative_indices = negative_indices[min_indices]
                # 添加所有符合条件的三元组，确保锚点索引小于正样本索引以去重
                for negative_idx in negative_indices:
                    if anchor_idx < positive_idx:
                        triplets.append((anchor_idx, positive_idx, negative_idx))
                    else:
                        triplets.append((positive_idx, anchor_idx, negative_idx))

                    # 检查是否达到最大三元组数量
                    if self.max_triplets is not None and len(triplets) >= self.max_triplets:
                        return triplets[: self.max_triplets]

        return triplets


class HardTripletSelector:
    """硬三元组选择器"""

    def __init__(self, margin=0.5, max_triplets=None):
        self.margin = margin
        self.max_triplets = max_triplets  # 限制三元组最大数量

    def __call__(self, embeddings, labels):
        """
        选择所有符合条件的硬三元组

        参数:
            embeddings: 嵌入向量，形状 [batch_size, embedding_dim]
            labels: 标签，形状 [batch_size]

        返回:
            三元组索引 (anchor_idx, positive_idx, negative_idx)
        """
        batch_size = embeddings.size(0)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        # sim_matirx = torch.matmul(embeddings, embeddings.t())

        distances = torch.cdist(embeddings, embeddings, p=2)

        # 计算所有样本对之间的欧氏距离平方
        # dot_product = torch.matmul(embeddings, embeddings.t())
        # square_norm = torch.diag(dot_product)
        # distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
        distances = torch.clamp(distances, min=0.0)

        # 创建标签掩码
        same_label_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).bool()
        same_label_mask.fill_diagonal_(False)  # 排除自身

        triplets = []

        # 遍历所有可能的锚点和正样本对
        for anchor_idx in range(batch_size):
            # 找到所有正样本
            positive_indices = torch.where(same_label_mask[anchor_idx])[0].tolist()

            if not positive_indices:
                continue

            # 对每个正样本，筛选负样本
            for positive_idx in positive_indices:
                pos_dist = distances[anchor_idx, positive_idx]

                # 负样本条件：不同标签且满足硬难条件
                negative_mask = ~same_label_mask[anchor_idx]
                negative_mask[anchor_idx] = False
                neg_distances = distances[anchor_idx]
                hard_mask = neg_distances < pos_dist
                valid_negative_mask = negative_mask & hard_mask

                # 获取符合条件的负样本
                negative_indices = torch.where(valid_negative_mask)[0].tolist()
                if len(negative_indices) == 0:
                    # 如果没有符合条件的负样本，选择距离最小的两个索引
                    negative_indices = torch.where(negative_mask)[0]
                    neg_distances = neg_distances[negative_indices]
                    min_indices = torch.argsort(neg_distances)[:2]
                    negative_indices = negative_indices[min_indices]

                # 添加所有符合条件的三元组，确保锚点索引小于正样本索引以去重
                for negative_idx in negative_indices:
                    if anchor_idx < positive_idx:
                        triplets.append((anchor_idx, positive_idx, negative_idx))
                    else:
                        triplets.append((positive_idx, anchor_idx, negative_idx))

                    # 检查是否达到最大三元组数量
                    if self.max_triplets is not None and len(triplets) >= self.max_triplets:
                        return triplets[: self.max_triplets]

        return triplets
