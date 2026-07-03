from mmengine.config import Config


def test_dinov3_triplet_config_loads():
    cfg = Config.fromfile('configs/triplet_alldata_dinov3_config.py')

    assert cfg.model.backbone_cfg.type == 'DinoV3Model'
    assert cfg.model.backbone_cfg.embedding_dim == 128
    assert cfg.model.backbone_cfg.hidden_dim == 512
    assert isinstance(cfg.model.backbone_cfg.train_last_blocks, int)
    assert cfg.model.backbone_cfg.train_last_blocks >= 0
    assert cfg.model.backbone_cfg.get('feature_mode', 'cls') == 'cls'
    assert cfg.model.memory_bank_size == 4096
    assert cfg.model.memory_triplets_per_pair == 2
    assert cfg.model.memory_use_if_triplets_below == 3
    assert 'arch' not in cfg.model.backbone_cfg
    assert 'pretrained' not in cfg.model.backbone_cfg
    assert 'freeze_base' not in cfg.model.backbone_cfg
    assert cfg.work_dir == './work_dirs/triplet_alldata_dinov3'


def test_dinov3_pooling_experiment_configs_load():
    patch_cfg = Config.fromfile(
        'configs/triplet_alldata_dinov3_patchmean_config.py')
    fusion_cfg = Config.fromfile(
        'configs/triplet_alldata_dinov3_fusion_config.py')

    assert patch_cfg.model.backbone_cfg.feature_mode == 'patch_mean'
    assert patch_cfg.work_dir == './work_dirs/triplet_alldata_dinov3_patchmean'
    assert fusion_cfg.model.backbone_cfg.feature_mode == 'cls_patch_mean'
    assert fusion_cfg.work_dir == './work_dirs/triplet_alldata_dinov3_fusion'


def test_dinov3_finetune_config_uses_lower_backbone_lr():
    cfg = Config.fromfile('configs/triplet_alldata_dinov3_ft_config.py')

    assert cfg.model.backbone_cfg.train_last_blocks == 2
    assert cfg.optim_wrapper.optimizer.lr == 1e-3
    assert (
        cfg.optim_wrapper.paramwise_cfg.custom_keys['backbone.base_model']
        .lr_mult == 0.1)
    assert cfg.work_dir == './work_dirs/triplet_alldata_dinov3_ft'


def test_triplet_selector_optimized_small_config_loads():
    cfg = Config.fromfile('configs/triplet_alldata_selector_opt_small_config.py')

    assert cfg.model.backbone_cfg.type == 'ConvNeXtFeatureExtractor'
    assert cfg.model.backbone_cfg.arch == 'small'
    assert cfg.model.backbone_cfg.pretrained is False
    assert cfg.model.backbone_cfg.hidden_dim == 512
    assert cfg.model.memory_bank_size == 4096
    assert cfg.model.memory_triplets_per_pair == 2
    assert cfg.model.memory_use_if_triplets_below == 3
    assert cfg.max_epochs == 6
    assert cfg.train_cfg.max_epochs == 6
    assert cfg.work_dir == './work_dirs/triplet_alldata_selector_opt_small'
