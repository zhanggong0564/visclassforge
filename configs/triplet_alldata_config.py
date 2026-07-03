_base_ = '_base_/default_runtime.py'

# 数据集配置：train / val 共用同一 data_root（AllData），通过两份预生成的
# 标注文件做 per-class 切分（用 tools/split_annotations.py 生成）。
data_root = '/home/zhanggong/workspace/AIVision/IndicatorLigh/mmengine-template/AllData'
image_size = (224, 224)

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
val_pipeline = [
    dict(type='mmcv.LoadImageFromFile'),
    dict(type='mmcv.Resize', scale=image_size),
    dict(
        type='mmcv.Normalize',
        to_rgb=True,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
    ),
]

train_dataloader = dict(
    batch_size=1,  # 被 batch_sampler 忽略
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    batch_sampler=dict(
        type='PerTypeBatchSampler',
        num_samples_per_class=4,
        # num_classes_per_class=None -> 每个 batch 取该 type 全部类别
        epochs_per_type=1,
        shuffle_types=True,
    ),
    dataset=dict(
        type='BalancedCategoryDataset',
        data_root=data_root,
        ann_file='train_annotations.txt',
        pipeline=train_pipeline,
        serialize_data=False,
    ),
    collate_fn=dict(type='default_collate'),
)

val_dataloader = dict(
    # RecognitionMetric 自身按 type 分组配对，验证集无需特殊 batch sampler。
    batch_size=64,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='BalancedCategoryDataset',
        data_root=data_root,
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
    backbone_cfg=dict(
        type='ConvNeXtFeatureExtractor',
        arch='base',
        pretrained=True,
        embedding_dim=128,
        hidden_dim=1024,
        freeze_base=True,
        init_cfg=None,
    ),
    loss_cfg=dict(margin=1.0),
    triplet_selector_cfg=dict(type='TripletSelector', margin=1.0, strategy='semihard'),
    # 补充同 type 的跨 batch 负样本，缓解当前 batch 负样本过 easy 时无梯度的问题。
    memory_bank_size=4096,
    memory_triplets_per_pair=2,
    memory_use_if_triplets_below=3,
    init_cfg=None,
)

# 优化器配置（freeze_base=True，仅训练投影头）
optimizer = dict(type='AdamW', lr=1e-3, betas=(0.9, 0.999), weight_decay=0.05)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

max_epochs = 50
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', T_max=max_epochs - 1, by_epoch=True, begin=1, end=max_epochs),
]

val_evaluator = dict(type='RecognitionMetric', similarity_threshold=0.5)
test_evaluator = val_evaluator

work_dir = './work_dirs/triplet_alldata'

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=20),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=5),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
