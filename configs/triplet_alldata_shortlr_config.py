_base_ = 'triplet_alldata_config.py'

# 控制变量实验 B：仅缩短训练 + 加速余弦退火，不使用动态 margin。
# 目的：隔离"提前退火 + 缩短训练"的单独效果。
# 对照组：triplet_alldata_config.py（基线，50 epoch + T_max=49）
# 对比组：triplet_alldata_dyn_config.py（短退火 + 动态 margin 同时）

max_epochs = 35

# 缩短 T_max 让余弦退火更早把 LR 压下来（同 epoch 处 LR 比 50-epoch 版更低）。
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=False, begin=0, end=500),
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs - 1,
        by_epoch=True,
        begin=1,
        end=max_epochs),
]
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=2)

work_dir = './work_dirs/triplet_alldata_shortlr'
