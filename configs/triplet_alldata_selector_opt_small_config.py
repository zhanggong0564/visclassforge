_base_ = 'triplet_alldata_config.py'

# Fast selector-mining experiment.
# Uses a small ConvNeXt without downloading pretrained weights so we can quickly
# inspect mining statistics emitted by TripletRecognizer.

max_epochs = 6

model = dict(
    backbone_cfg=dict(
        _delete_=True,
        type='ConvNeXtFeatureExtractor',
        arch='small',
        pretrained=False,
        embedding_dim=128,
        hidden_dim=512,
        freeze_base=False,
        init_cfg=None,
    ))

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

work_dir = './work_dirs/triplet_alldata_selector_opt_small'
