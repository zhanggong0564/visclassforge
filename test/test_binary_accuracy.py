import torch

from mmengine_template.evaluation.accuracy import BinaryAccuracy


def test_binary_accuracy_uses_configured_threshold():
    metric = BinaryAccuracy(threshold=0.7)
    results = [
        {'pred_score': torch.tensor([0.8]), 'gt_label': torch.tensor([1])},
        {'pred_score': torch.tensor([0.6]), 'gt_label': torch.tensor([0])},
        {'pred_score': torch.tensor([0.9]), 'gt_label': torch.tensor([0])},
    ]

    assert abs(metric.compute_metric(results)['ACC'] - 2 / 3) < 1e-6
