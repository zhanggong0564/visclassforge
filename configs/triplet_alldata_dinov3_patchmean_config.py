_base_ = 'triplet_alldata_dinov3_config.py'

model = dict(
    backbone_cfg=dict(
        feature_mode='patch_mean',
    ),
)

work_dir = './work_dirs/triplet_alldata_dinov3_patchmean'
