'''
@Author       : gongzhang4
@Date         : 2025-11-21 18:17:14
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-24 11:27:44
@FilePath     : ACC.py
@Description  :
'''

from mmeval import BaseMetric
import torch

from mmengine_template.registry import METRICS


@METRICS.register_module()
class Accuracy(BaseMetric):
    """计算分类准确率的评估指标类

    参数:
        topk: 计算前k个准确率，默认计算top-1和top-5
        collect_device: 收集数据的设备，默认为'cpu'
    """

    def __init__(self, topk=(1,), **kwargs):
        super().__init__(**kwargs)
        self.topk = topk

    def add(self, data_batch, data_samples):
        """处理单个批次数据并计算指标

        参数:
            data_batch: 数据批次
            data_samples: 包含预测结果的数据样本列表，每个样本应包含:
                         - 'pred_score': 模型预测的得分
                         - 'gt_label': 真实标签
        """
        for data_sample in data_samples:
            pred_score = data_sample.get('pred_score', None)
            gt_label = data_sample.get('label', None)

            if pred_score is not None and gt_label is not None:
                # 保存当前样本的预测和真实标签
                self._results.append({'pred_score': pred_score, 'gt_label': gt_label})

    def compute_metric(self, results):
        """汇总所有样本的结果并计算准确率

        返回:
            包含每个topk准确率的字典
        """
        if len(results) == 0:
            return {f'top{k}': 0.0 for k in self.topk}

        # 合并所有预测分数和真实标签
        pred_scores = torch.cat([result['pred_score'] for result in results])
        predictions = (pred_scores > 0.5).long().squeeze(1)
        gt_labels = torch.cat([result['gt_label'] for result in results])

        # 确保真实标签是一维的
        if gt_labels.ndim > 1:
            gt_labels = gt_labels.squeeze()

        # 计算不同topk的准确率
        accuracy_results = dict()
        # 计算准确率
        acc = (predictions == gt_labels).sum().item() / len(gt_labels)
        accuracy_results['ACC'] = acc

        return accuracy_results
