from pathlib import Path

import numpy as np
import torch

from mmengine_template.datasets import (BalancedCategoryDataset,
                                        IndicatorLightDataset)


def _pipeline(data_info):
    return {'img': np.zeros((8, 9, 3), dtype=np.float32)}


def test_indicator_dataset_returns_single_chw_sample(tmp_path):
    ann_file = Path(tmp_path) / 'indicator.txt'
    ann_file.write_text('0/a.jpg 0\n', encoding='utf-8')
    dataset = IndicatorLightDataset(
        data_root=str(tmp_path),
        ann_file=str(ann_file),
        pipeline=[_pipeline],
        serialize_data=False)

    sample = dataset[0]

    assert sample['inputs'].shape == (3, 8, 9)
    assert sample['data_samples']['label'] == 0


def test_balanced_dataset_returns_single_chw_sample(tmp_path):
    ann_file = Path(tmp_path) / 'balanced.txt'
    ann_file.write_text('type_a 0/a.jpg 0\n', encoding='utf-8')
    dataset = BalancedCategoryDataset(
        data_root=str(tmp_path),
        ann_file=str(ann_file),
        pipeline=[_pipeline],
        serialize_data=False)

    sample = dataset[0]

    assert isinstance(sample['inputs'], torch.Tensor)
    assert sample['inputs'].shape == (3, 8, 9)
    assert sample['data_samples']['type_name'] == 'type_a'
