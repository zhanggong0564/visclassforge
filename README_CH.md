# VisClassForge

VisClassForge 是一个基于 MMEngine 的视觉模型训练工程，主要用于分类模型训练和特征/度量学习模型训练。项目保留 MMEngine Config 与 Registry 的轻量工作流，并围绕图像分类、ArcFace、Triplet、embedding 特征训练和识别指标评估组织代码。

主要训练方向：

- 分类模型训练，包括指示灯分类和二分类任务。
- 特征模型训练，包括 embedding、Triplet、ArcFace 与相似度评估任务。

## 安装
1. 按照官方指南安装 PyTorch
2. 安装MMEngine
```bash
pip install -U openmim
mim install mmengine
python -c 'from mmengine.utils.dl_utils import collect_env;print(collect_env())'
```
3. 如果需要安装MMCV，请按照以下命令安装：
```bash
mim install "mmcv>=2.0.0"
```
## 目录结构
```bash
├── configs                                 常用的基础配置文件。
├── demo
│   ├── visclassforge_demo.py               通用演示脚本
├── visclassforge
│   ├── datasets
│   │   ├── __init__.py
│   │   ├── datasets.py                     在此处自定义数据集
│   │   └── transforms.py                   在此处自定义数据变换
│   ├── engine
│   │   ├── __init__.py
│   │   ├── hooks.py                        在此处自定义钩子
│   │   ├── optimizers.py                   不太常用。在此处自定义优化器
│   │   ├── optim_wrappers.py               不太常用。在此处自定义优化器包装器
│   │   ├── optim_wrapper_constructors.py   不太常用。在此处自定义优化器包装器构造函数
│   │   └── schedulers.py                   在此处自定义学习率/动量调度器
│   ├── evaluation
│   │   ├── __init__.py
│   │   ├── evaluator.py                    不太常用。在此处自定义评估器
│   │   └── metrics.py                      在此处自定义评估指标
│   ├── infer
│   │   ├── inference.py                    用于演示脚本。在此处自定义推理器
│   │   └── __init__.py
│   ├── __init__.py
│   ├── models
│   │   ├── __init__.py
│   │   ├── model.py                        在此处自定义模型
│   │   ├── weight_init.py                  此处不太常用。在此处自定义初始化器
│   │   └── wrappers.py                     此处不太常用。在此处自定义包装器
│   ├── registry.py
│   └── version.py
├── tools                                   通用训练/测试脚本
```

## 使用方式

通过 `configs/` 中的配置文件配合 `tools/` 下的通用脚本运行训练和测试：

```bash
python tools/train.py configs/arcface_indicator_config.py
python tools/train.py configs/triplet_alldata_config.py
python tools/test.py configs/triplet_alldata_config.py <checkpoint>
```

新增组件时请放在 `visclassforge` 包内，并通过 `visclassforge/registry.py` 中的本地注册器注册。默认 MMEngine scope 为 `visclassforge`。
