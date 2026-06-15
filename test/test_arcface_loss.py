import torch

from mmengine_template.models.losses.arcface import ArcFaceLoss


def test_loss_is_finite_on_extreme_cosine():
    loss_fn = ArcFaceLoss(
        num_classes=5, embedding_size=8, margin=0.5, scale=64.0)
    with torch.no_grad():
        feature = torch.nn.functional.normalize(loss_fn.weight[0], dim=0)
    features = feature.unsqueeze(0).repeat(4, 1)
    labels = torch.zeros(4, dtype=torch.long)

    assert torch.isfinite(loss_fn(features, labels))


def test_margin_constants_follow_module_dtype():
    loss_fn = ArcFaceLoss(num_classes=3, embedding_size=4).double()

    assert loss_fn.cos_m.dtype == torch.float64
