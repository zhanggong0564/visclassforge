_base_ = 'triplet_alldata_config.py'

# 在 AllData 三元组配置基础上：同时引入加速退火 + 动态 margin（非控制变量实验）。
# ⚠ 注意：此配置同时改了两个变量，无法区分各自贡献。
#   若需控制变量分析，请使用：
#   - triplet_alldata_dynmargin_config.py  （仅动态 margin）
#   - triplet_alldata_shortlr_config.py    （仅加速退火 + 缩短训练）
# 动机：上一版前 ~28 epoch 在高 LR 平台空转、train loss 早早归零（三元组饥饿）。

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

# 初始 margin 设为动态起点（DynamicMarginHook 每个 epoch 开始会覆盖三处 margin）。
model = dict(
    loss_cfg=dict(margin=0.3),
    triplet_selector_cfg=dict(margin=0.3),
)

# 动态 margin：0.3 -> 1.2，前 30 个 epoch 线性爬升，之后维持 1.2。
# 模型变强时约束同步变难，避免 loss 归零、保持可学三元组。
custom_hooks = [
    dict(
        type='DynamicMarginHook',
        start_margin=0.3,
        end_margin=1.2,
        begin_epoch=0,
        end_epoch=30),
]

work_dir = './work_dirs/triplet_alldata_dyn'
