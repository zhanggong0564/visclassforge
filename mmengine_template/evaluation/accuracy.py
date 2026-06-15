import torch
from mmeval import BaseMetric

from mmengine_template.registry import METRICS


@METRICS.register_module()
class BinaryAccuracy(BaseMetric):
    """按阈值计算 sigmoid 二分类准确率。"""

    def __init__(self, threshold=0.5, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def add(self, data_batch, data_samples):
        for data_sample in data_samples:
            pred_score = data_sample.get('pred_score')
            label = data_sample.get('label')
            if pred_score is not None and label is not None:
                self._results.append({
                    'pred_score': pred_score,
                    'gt_label': label
                })

    def compute_metric(self, results):
        if not results:
            return {'ACC': 0.0}
        scores = torch.cat([item['pred_score'] for item in results]).reshape(-1)
        labels = torch.cat([
            torch.as_tensor(item['gt_label']) for item in results
        ]).reshape(-1)
        predictions = (scores > self.threshold).long()
        return {'ACC': (predictions == labels).float().mean().item()}
