_base_ = '_base_/default_runtime.py'
# 数据集配置
train_root = "./data/train"
val_root = "./data/val"
image_size = (224, 224)
# default_scope = 'mmengine_template'
# from mmcv.transforms import (
#     LoadImageFromFile,
#     Resize,
#     RandomFlip,
#     Normalize,
#     ToTensor,
# )


# train_pipeline = [
#     dict(type=LoadImageFromFile),
#     dict(type=Resize, scale=(256, 256)),
#     dict(type=RandomFlip, prob=0.5, direction='horizontal'),
#     dict(type=RandomFlip, prob=0.2, direction='vertical'),
#     dict(type=Resize, scale=(224, 224)),
#     dict(
#         type=Normalize,
#         to_rgb=True,
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#     ),
# ]
train_pipeline = [
    dict(type='mmcv.LoadImageFromFile'),
    dict(type='mmcv.Resize', scale=(256, 256)),
    dict(type='mmcv.RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='mmcv.RandomFlip', prob=0.2, direction='vertical'),
    dict(type='mmcv.Resize', scale=image_size),
    dict(
        type='mmcv.Normalize',
        to_rgb=True,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
    ),
]


train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(
        type='PerTypeBatchSampler', num_samples_per_class=2, epochs_per_type=1, shuffle_types=True, batch_size=32
    ),
    dataset=dict(
        type='BalancedCategoryDataset',
        data_root=train_root,
        ann_file='train_annotations.txt',
        pipeline=train_pipeline,
        serialize_data=False,
    ),
    collate_fn=dict(type='default_collate'),
)
# val_pipeline = [
#     dict(type=LoadImageFromFile),
#     dict(type=Resize, scale=(224, 224)),
#     dict(type=Normalize, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
# ]
val_pipeline = [
    dict(type='mmcv.LoadImageFromFile'),
    dict(type='mmcv.Resize', scale=image_size),
    dict(type='mmcv.Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
]

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='PerTypeBatchSampler', num_samples_per_class=2, epochs_per_type=1, shuffle_types=True, batch_size=32
    ),
    dataset=dict(
        type='BalancedCategoryDataset',
        data_root=val_root,
        ann_file='val_annotations.txt',
        pipeline=val_pipeline,
        serialize_data=False,
    ),
    collate_fn=dict(type='default_collate'),
)
test_dataloader = val_dataloader

# 模型配置
model = dict(
    type='TripletRecognizer',
    backbone_cfg=dict(pretrained=True, embedding_dim=128, freeze_base=True, init_cfg=None),  # 是否冻结基础模型参数
    loss_cfg=dict(
        margin=1.0,
    ),
    triplet_selector_cfg=dict(
        margin=1,
    ),
    init_cfg=None,
)

# 优化器配置
optimizer = dict(type='AdamW', lr=1e-3, betas=(0.9, 0.999), weight_decay=0.05)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', T_max=29, by_epoch=True, begin=1, end=30),
]
val_evaluator = dict(type='RecognitionMetric', similarity_threshold=0.5)
test_evaluator = val_evaluator

work_dir = './work_dirs/type_sampler_experiment'

# 运行时钩子
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=110, val_interval=2)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
