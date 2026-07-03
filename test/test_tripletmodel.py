from unittest.mock import patch

import torch
import torch.nn as nn

from visclassforge.models import TripletRecognizer


def test_triplet_recognizer_returns_mining_stats_in_loss_dict():
    class StaticBackbone(nn.Module):

        def forward(self, inputs):
            return torch.tensor(
                [[1.0, 0.0], [0.8, 0.2], [0.7, 0.3], [-1.0, 0.0]],
                device=inputs.device)

    with patch('visclassforge.models.triplet_recognizer.MODELS.build',
               return_value=StaticBackbone()):
        model = TripletRecognizer(
            backbone_cfg=dict(type='StaticBackbone'),
            loss_cfg=dict(margin=0.5),
            triplet_selector_cfg=dict(
                type='TripletSelector', margin=0.5, strategy='semihard'))

    outputs = model(
        torch.randn(4, 3, 8, 8),
        data_samples=dict(label=torch.tensor([0, 0, 1, 1])),
        mode='loss')

    assert set([
        'triplet_count',
        'triplet_positive_pairs',
        'triplet_semihard_selected',
        'triplet_easy_skipped',
    ]).issubset(outputs)
    assert outputs['triplet_count'].item() > 0


def test_triplet_recognizer_zero_triplet_loss_keeps_graph_connected():
    class StaticBackbone(nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, inputs):
            return inputs[:, :2, 0, 0] * self.weight

    with patch('visclassforge.models.triplet_recognizer.MODELS.build',
               return_value=StaticBackbone()):
        model = TripletRecognizer(
            backbone_cfg=dict(type='StaticBackbone'),
            loss_cfg=dict(margin=0.5),
            triplet_selector_cfg=dict(
                type='TripletSelector', margin=0.5, strategy='semihard'))

    outputs = model(
        torch.randn(2, 3, 8, 8),
        data_samples=dict(label=torch.tensor([0, 1])),
        mode='loss')

    assert outputs['triplet_count'].item() == 0
    assert outputs['loss'].grad_fn is not None


def test_triplet_recognizer_uses_same_type_memory_negatives():
    class QueueBackbone(nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.calls = [
                torch.tensor([[0.8, 0.2]]),
                torch.tensor([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]]),
            ]

        def forward(self, inputs):
            embeddings = self.calls.pop(0).to(inputs.device)
            return embeddings * self.weight

    with patch('visclassforge.models.triplet_recognizer.MODELS.build',
               return_value=QueueBackbone()):
        model = TripletRecognizer(
            backbone_cfg=dict(type='QueueBackbone'),
            loss_cfg=dict(margin=0.5),
            triplet_selector_cfg=dict(
                type='TripletSelector', margin=0.5, strategy='semihard'),
            memory_bank_size=8,
            memory_triplets_per_pair=1)

    warmup = model(
        torch.randn(1, 3, 8, 8),
        data_samples=dict(label=torch.tensor([1]), type_name=['A']),
        mode='loss')
    assert warmup['triplet_memory_size'].item() == 1

    outputs = model(
        torch.randn(3, 3, 8, 8),
        data_samples=dict(label=torch.tensor([0, 0, 1]), type_name=['A'] * 3),
        mode='loss')

    assert outputs['triplet_count'].item() == 1
    assert outputs['triplet_memory_selected'].item() == 1
    assert outputs['loss'].item() > 0


def test_triplet_recognizer_skips_memory_when_batch_has_enough_triplets():
    class StaticBackbone(nn.Module):

        def forward(self, inputs):
            return torch.tensor(
                [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0],
                 [0.1, 0.9], [0.2, 0.8]],
                device=inputs.device)

    with patch('visclassforge.models.triplet_recognizer.MODELS.build',
               return_value=StaticBackbone()):
        model = TripletRecognizer(
            backbone_cfg=dict(type='StaticBackbone'),
            loss_cfg=dict(margin=1.0),
            triplet_selector_cfg=dict(
                type='TripletSelector', margin=1.0, strategy='semihard'),
            memory_bank_size=8,
            memory_triplets_per_pair=1,
            memory_use_if_triplets_below=2)

    model.memory_bank['A'] = [(1, torch.tensor([0.95, 0.05]))]

    outputs = model(
        torch.randn(6, 3, 8, 8),
        data_samples=dict(
            label=torch.tensor([0, 0, 0, 1, 1, 1]), type_name=['A'] * 6),
        mode='loss')

    assert outputs['triplet_selected_triplets'].item() >= 2
    assert outputs['triplet_memory_selected'].item() == 0


if __name__=="__main__":
    inputs = torch.randn(6,3,224,224)
    model = TripletRecognizer(backbone_cfg={'pretrained': True},
                              loss_cfg={'margin': 0.5},
                              triplet_selector_cfg={'margin': 0.5})
    data_samples = [{'gt_label': 0}, {'gt_label': 1},{'gt_label':2},{'gt_label':0},{'gt_label':1},{'gt_label':2}]
    y = model(inputs,data_samples=data_samples,mode="loss")
    print(y.shape)
