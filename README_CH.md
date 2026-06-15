# MMLite

MMLite 是一个基于 MMEngine 的轻量级模型库，用于快速构建和训练模型。MMEngine 中的 Config&Registry 为开发者提供了一种优雅的解决方案，用于自定义模块和记录实验信息。然而，由于 Config&Registry 系统的学习曲线，开发者在开发过程中经常遇到一些问题。因此，我们提供了MMEngine 轻量开发框架，用于定制自己的训练框架。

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
│   ├── mmengine_template_demo.py           通用演示脚本
├── mmengine_template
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

