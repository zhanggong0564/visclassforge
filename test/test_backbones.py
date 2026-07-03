from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from mmengine.registry import init_default_scope

from visclassforge.registry import MODELS


def test_convnext_backbones_build_from_registry():
    init_default_scope('visclassforge')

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


def test_dinov3_forward_returns_embedding_shape():
    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=8)
            self.proj = nn.Linear(3, 8)

        def forward(self, pixel_values):
            pooled = pixel_values.mean(dim=(2, 3))
            cls_feature = self.proj(pooled)
            hidden_state = cls_feature[:, None, :]
            return SimpleNamespace(last_hidden_state=hidden_state)

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = FakeDino()
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                freeze=True))

    embeddings = model(torch.randn(2, 3, 224, 224))

    assert embeddings.shape == (2, 4)
    assert torch.isfinite(embeddings).all()


def test_dinov3_projection_uses_configured_hidden_dim():
    base_model = nn.Linear(1, 1)
    base_model.config = Mock(hidden_size=8)

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = base_model
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                hidden_dim=16,
                freeze=True))

    assert model.projection[0].out_features == 16
    assert model.projection[1].num_features == 16
    assert model.projection[-1].out_features == 4


def test_dinov3_can_fuse_cls_and_patch_mean_features():
    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=8)

        def forward(self, pixel_values):
            batch_size = pixel_values.shape[0]
            hidden_state = torch.arange(
                batch_size * 5 * 8, dtype=pixel_values.dtype).reshape(
                    batch_size, 5, 8)
            return SimpleNamespace(last_hidden_state=hidden_state)

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = FakeDino()
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                hidden_dim=16,
                feature_mode='cls_patch_mean',
                freeze=True))

    embeddings = model(torch.randn(2, 3, 224, 224))

    assert model.projection[0].in_features == 16
    assert embeddings.shape == (2, 4)


def test_dinov3_patch_mean_skips_register_tokens():
    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=2, num_register_tokens=2)

        def forward(self, pixel_values):
            batch_size = pixel_values.shape[0]
            cls_token = torch.zeros(batch_size, 1, 2)
            register_tokens = torch.full((batch_size, 2, 2), 1000.0)
            patch_tokens = torch.tensor(
                [[[2.0, 4.0], [6.0, 8.0]]]).repeat(batch_size, 1, 1)
            return SimpleNamespace(
                last_hidden_state=torch.cat(
                    [cls_token, register_tokens, patch_tokens], dim=1))

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = FakeDino()
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=2,
                hidden_dim=4,
                feature_mode='patch_mean',
                freeze=True))

    class CaptureProjection(nn.Module):

        def __init__(self):
            super().__init__()
            self.features = None

        def forward(self, features):
            self.features = features.detach()
            return features

    model.projection = CaptureProjection()

    embeddings = model(torch.randn(1, 3, 224, 224))

    assert torch.equal(model.projection.features, torch.tensor([[4.0, 6.0]]))
    assert torch.equal(embeddings, torch.tensor([[4.0, 6.0]]))


def test_dinov3_uses_no_grad_for_frozen_backbone_forward():
    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=8)
            self.linear = nn.Linear(1, 1)
            self.grad_enabled_during_forward = None

        def forward(self, pixel_values):
            self.grad_enabled_during_forward = torch.is_grad_enabled()
            batch_size = pixel_values.shape[0]
            return SimpleNamespace(
                last_hidden_state=torch.ones(batch_size, 1, 8))

    fake_dino = FakeDino()

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = fake_dino
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                freeze=True))

    model(torch.randn(2, 3, 224, 224))

    assert fake_dino.grad_enabled_during_forward is False


def test_dinov3_train_last_blocks_unfreezes_only_tail_blocks_and_norm():
    class FakeEncoder(nn.Module):

        def __init__(self):
            super().__init__()
            self.layer = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=8)
            self.encoder = FakeEncoder()
            self.norm = nn.LayerNorm(8)

        def forward(self, pixel_values):
            batch_size = pixel_values.shape[0]
            return SimpleNamespace(
                last_hidden_state=torch.ones(batch_size, 1, 8))

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = FakeDino()
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                freeze=True,
                train_last_blocks=2))

    layers = model.base_model.encoder.layer

    assert all(not parameter.requires_grad
               for layer in layers[:2] for parameter in layer.parameters())
    assert all(parameter.requires_grad
               for layer in layers[2:] for parameter in layer.parameters())
    assert all(parameter.requires_grad
               for parameter in model.base_model.norm.parameters())


def test_dinov3_train_last_blocks_supports_top_level_layer_list():
    class FakeDino(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = Mock(hidden_size=8)
            self.layer = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
            self.norm = nn.LayerNorm(8)

        def forward(self, pixel_values):
            batch_size = pixel_values.shape[0]
            return SimpleNamespace(
                last_hidden_state=torch.ones(batch_size, 1, 8))

    with patch('transformers.AutoModel.from_pretrained') as load_model:
        load_model.return_value = FakeDino()
        model = MODELS.build(
            dict(
                type='DinoV3Model',
                model_name='local-test-model',
                embedding_dim=4,
                freeze=True,
                train_last_blocks=2))

    layers = model.base_model.layer

    assert all(not parameter.requires_grad
               for layer in layers[:2] for parameter in layer.parameters())
    assert all(parameter.requires_grad
               for layer in layers[2:] for parameter in layer.parameters())
    assert all(parameter.requires_grad
               for parameter in model.base_model.norm.parameters())
