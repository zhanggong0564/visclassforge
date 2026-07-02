# VisClassForge

**VisClassForge** is an MMEngine-based training project for visual classification models and feature embedding models. It keeps the lightweight Config/Registry workflow from MMEngine while focusing on practical image classification, metric learning, ArcFace, triplet training, and experiment iteration.

The project provides reusable datasets, samplers, backbones, task models, metrics, hooks, and train/test/export scripts for two main workflows:

- Classification model training, including indicator-light and binary classification tasks.
- Feature model training, including embedding, triplet, ArcFace, and recognition-style evaluation tasks.

## Installation

1. Follow the [official guide](https://pytorch.org/get-started/locally/) to install PyTorch.
2. Install MMEngine
   ```bash
   pip install -U openmim
   mim install mmengine
   python -c 'from mmengine.utils.dl_utils import collect_env;print(collect_env())'
   ```
3. If MMCV is required:
   ```bash
   mim install "mmcv>=2.0.0"
   ```

## Directory structure

```bash
├── configs                                 Commonly used base config file.
├── demo
│   ├── visclassforge_demo.py               General demo script
├── visclassforge
│   ├── datasets
│   │   ├── __init__.py
│   │   ├── datasets.py                     Customize your dataset here
│   │   └── transforms.py                   Customize your data transform here
│   ├── engine
│   │   ├── __init__.py
│   │   ├── hooks.py                        Customize your hooks here
│   │   ├── optimizers.py                   Less commonly used. Customize your optimizer here
│   │   ├── optim_wrappers.py               Less commonly used. Customize your optimizer wrapper here
│   │   ├── optim_wrapper_constructors.py   Less commonly used. Customize your optimizer wrapper constructor here
│   │   └── schedulers.py                   Customize your lr/momentum scheduler here
│   ├── evaluation
│   │   ├── __init__.py
│   │   ├── evaluator.py                    Less commonly used. Customize your evaluator here
│   │   └── metrics.py                      Customize your metric here.
│   ├── infer
│   │   ├── inference.py                    Used for demo script. Customize your inferencer here
│   │   └── __init__.py
│   ├── __init__.py
│   ├── models
│   │   ├── __init__.py
│   │   ├── model.py                        Customize your model here.
│   │   ├── weight_init.py                  Less commonly used here. Customize your initializer here.
│   │   └── wrappers.py                     Less commonly used here. Customize your wrapper here.
│   ├── registry.py
│   └── version.py
├── tools                                   General train/test script
```

## How to use

Use the config files in `configs/` with the general scripts in `tools/`:

```bash
python tools/train.py configs/arcface_indicator_config.py
python tools/train.py configs/triplet_alldata_config.py
python tools/test.py configs/triplet_alldata_config.py <checkpoint>
```

When adding new components, keep them under the `visclassforge` package and register them through the local registries in `visclassforge/registry.py`. The default MMEngine scope is `visclassforge`.
