_base_ = 'triplet_alldata_config.py'

# 控制变量实验 A：仅加动态 margin，保持原始 50 epoch + 原始余弦退火不变。
# 目的：隔离动态 margin（0.3→1.2）的单独效果。
# 对照组：triplet_alldata_config.py（基线，固定 margin=1.0）

# 初始 margin 设为动态起点（DynamicMarginHook 每个 epoch 开始会覆盖三处 margin）。
model = dict(
    loss_cfg=dict(margin=0.3),
    triplet_selector_cfg=dict(margin=0.3),
)

# 动态 margin：0.3 → 1.2，前 30 个 epoch 线性爬升，之后维持 1.2。
custom_hooks = [
    dict(
        type='DynamicMarginHook',
        start_margin=0.3,
        end_margin=1.2,
        begin_epoch=0,
        end_epoch=30),
]

work_dir = './work_dirs/triplet_alldata_dynmargin'
