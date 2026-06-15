from mmeval import BaseMetric
import torch
import numpy as np

from mmengine_template.registry import METRICS
from typing import Dict, List, Optional


@METRICS.register_module()
class RecognitionMetric(BaseMetric):
    """计算拒识率和误识率的评估指标类（按批次计算）

    拒识率：同一个类别的相似度大于阈值为拒识
    误识率：不同类别的相似度小于阈值为误识别

    参数:
        similarity_threshold: 相似度阈值，默认为0.5
        collect_device: 收集数据的设备，默认为'cpu'
    """

    def __init__(self, similarity_threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.similarity_threshold = similarity_threshold
        # 用于存储每个批次的计算结果
        self.batch_results = []

    def add(self, data_batch: Dict, data_samples: List[Dict]):
        """处理单个批次数据并计算指标

        参数:
            data_batch: 数据批次（未直接使用）
            data_samples: 包含预测结果的数据样本列表，每个样本应包含:
                         - 'embedding': 模型预测的嵌入向量
                         - 'gt_label': 真实标签
        """
        # 提取当前批次的所有嵌入向量和标签
        batch_metrics = self._compute_batch_metrics(
            data_samples[0]['embedding'],
            torch.tensor(data_samples[0]['label'], device=data_samples[0]['embedding'].device),
        )

        # 保存当前批次的结果
        self._results.append(batch_metrics)

    def _compute_batch_metrics(self, embeddings: torch.Tensor, labels: torch.Tensor) -> Dict:
        """计算单个批次的拒识率和误识率"""
        batch_size = embeddings.shape[0]
        if batch_size < 2:
            # 批次大小小于2时无法计算成对相似度，返回空结果
            return {
                'batch_size': batch_size,
                'rejection_rate': 0.0,
                'misrecognition_rate': 0.0,
                'num_same_pairs': 0,
                'num_different_pairs': 0,
            }

        # 归一化嵌入向量并计算余弦相似度矩阵
        # embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        similarity_matrix = torch.matmul(embeddings, embeddings.T)  # 形状: [batch_size, batch_size]

        # 创建标签相同的掩码矩阵（排除对角线）
        same_label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
        same_label_mask = same_label_mask & ~torch.eye(batch_size, dtype=bool, device=embeddings.device)

        # 计算拒识率
        rejection_mask = (similarity_matrix < self.similarity_threshold) & same_label_mask
        num_rejections = rejection_mask.sum().item()
        num_same_pairs = same_label_mask.sum().item()
        rejection_rate = num_rejections / num_same_pairs if num_same_pairs > 0 else 0.0

        # 计算误识率
        different_label_mask = ~same_label_mask & ~torch.eye(batch_size, dtype=bool, device=embeddings.device)
        misrecognition_mask = (similarity_matrix > self.similarity_threshold) & different_label_mask
        num_misrecognitions = misrecognition_mask.sum().item()
        num_different_pairs = different_label_mask.sum().item()
        misrecognition_rate = num_misrecognitions / num_different_pairs if num_different_pairs > 0 else 0.0

        return {
            'batch_size': batch_size,
            'rejection_rate': rejection_rate,
            'misrecognition_rate': misrecognition_rate,
            'num_same_pairs': num_same_pairs,
            'num_different_pairs': num_different_pairs,
            'num_rejections': num_rejections,
            'num_misrecognitions': num_misrecognitions,
        }

    def compute_metric(self, results: List[Dict]) -> Dict:
        """汇总所有批次的结果并返回最终指标

        参数:
            results: 所有批次的计算结果列表

        返回:
            包含每个批次指标和整体平均指标的字典
        """
        # 计算整体汇总指标
        total_samples = sum(res['batch_size'] for res in results)
        total_same_pairs = sum(res['num_same_pairs'] for res in results)
        total_different_pairs = sum(res['num_different_pairs'] for res in results)
        total_rejections = sum(res['num_rejections'] for res in results)
        total_misrecognitions = sum(res['num_misrecognitions'] for res in results)

        # 计算整体拒识率和误识率
        overall_rejection_rate = total_rejections / total_same_pairs if total_same_pairs > 0 else 0.0
        overall_misrecognition_rate = (
            total_misrecognitions / total_different_pairs if total_different_pairs > 0 else 0.0
        )

        return {
            # 整体指标
            "overall": overall_rejection_rate + overall_misrecognition_rate,
            'overall_rejection_rate': overall_rejection_rate,
            'overall_misrecognition_rate': overall_misrecognition_rate,
            'total_samples': total_samples,
            'total_same_pairs': total_same_pairs,
            'total_different_pairs': total_different_pairs,
            # # 每个批次的详细指标（便于分析批次差异）
            # 'batch_details': results
        }
