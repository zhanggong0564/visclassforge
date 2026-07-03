_base_ = 'triplet_alldata_dinov3_config.py'

# DINOv3 lightweight fine-tuning:
# Projection head keeps the base lr=1e-3. The DINOv3 backbone uses 0.1x lr
# on the unfrozen tail blocks to adapt gently without disturbing pretraining.

model = dict(backbone_cfg=dict(train_last_blocks=2))

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=1e-3, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.base_model': dict(lr_mult=0.1),
        }),
)

work_dir = './work_dirs/triplet_alldata_dinov3_ft'
