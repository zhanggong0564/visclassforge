_base_ = 'triplet_alldata_config.py'

# 在已验证的冻结配方（静态 margin=1.0、50ep、原退火，best overall 0.0117）基础上，
# 只改一个变量：解冻 backbone + 差异化学习率微调，用于干净对照"微调主干是否有用"。
# 投影头用基准 lr=1e-3；ConvNeXt 主干用 lr_mult=0.1 → 1e-4，轻微微调避免破坏预训练
# 特征并降低小样本过拟合风险。

model = dict(backbone_cfg=dict(freeze_base=False))

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=1e-3, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            # 主干（base_model）用 0.1 倍学习率；其余（embedding_head）用基准 lr。
            'backbone.base_model': dict(lr_mult=0.01),
        }),
)

work_dir = './work_dirs/triplet_alldata_ft'
