_base_ = 'triplet_alldata_config.py'

# DINOv3 baseline:
# Keep the AllData triplet recipe unchanged and only replace the ConvNeXt
# feature extractor with a frozen DINOv3 ViT-B/16 backbone plus a trainable
# projection head. This isolates the backbone feature quality from scheduler,
# margin, sampler, and epoch-count changes.

model = dict(
    backbone_cfg=dict(
        _delete_=True,
        type='DinoV3Model',
        model_name='facebook/dinov3-vitb16-pretrain-lvd1689m',
        embedding_dim=128,
        hidden_dim=512,
        freeze=True,
        train_last_blocks=2,
        init_cfg=None,
    ),
)

work_dir = './work_dirs/triplet_alldata_dinov3'
