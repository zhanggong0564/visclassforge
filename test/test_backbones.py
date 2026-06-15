from unittest.mock import Mock, patch

import torch.nn as nn

from mmengine.registry import init_default_scope

from mmengine_template.registry import MODELS


def test_convnext_backbones_build_from_registry():
    init_default_scope('mmengine_template')

    feature_model = MODELS.build(
        dict(
            type='ConvNeXtFeatureExtractor',
            arch='small',
            pretrained=False,
            embedding_dim=16,
            hidden_dim=32))
    classifier = MODELS.build(
        dict(
            type='ConvNeXtModel',
            arch='small',
            pretrained=False,
            num_classes=1))

    assert feature_model.embedding_head[-1].normalized_shape == (16, )
    assert classifier.backbone.classifier[2].out_features == 1


def test_dinov3_loads_weights_only_when_instantiated():
    base_model = nn.Linear(1, 1)
    base_model.config = Mock(hidden_size=8)
    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = base_model
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                freeze=True))

    load_model.assert_called_once_with('local-test-model')
    assert all(not parameter.requires_grad
               for parameter in model.base_model.parameters())
