# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目说明

仓库虽然命名为 `mmengine-template`（README 也仍在描述上游通用的
[MMEngine](https://github.com/open-mmlab/mmengine) 模板），但这里的代码其实是在该模板之上构建的一个具体的
**指示灯 / 线缆图像识别**项目。原始模板里"把 `CustomModel` 改名为你的真实模型"那套脚手架代码与真实任务代码
并存（例如 `models/model.py`、`infer/inference.py` 仍是未改动的占位文件），因此不要默认每个文件都是有效的——
真正在用的是下文描述的 ArcFace / Triplet / Wire 这套代码。

## 常用命令

仓库**没有 `setup.py` / `pip install -e`**——通过 `PYTHONPATH` 就地运行。`tools/*.sh` 脚本会自动把
`PYTHONPATH` 设为仓库根目录；直接调用 `tools/*.py` 时需要自行加上 `PYTHONPATH=.`。

```bash
# 环境（需先按 pytorch.org 安装 PyTorch）
pip install -U openmim && mim install mmengine "mmcv>=2.0.0"
# 代码还依赖：mmeval（评估指标）、transformers（DINOv3 骨干网络）

# 训练
PYTHONPATH=. python tools/train.py configs/arcface_indicator_config.py
PYTHONPATH=. python tools/train.py configs/arcface_indicator_config.py --amp --resume
bash tools/dist_train.sh configs/arcface_indicator_config.py <NUM_GPUS>

# 测试 / 评估
PYTHONPATH=. python tools/test.py <config> <checkpoint.pth> --out results.pkl
bash tools/dist_test.sh <config> <checkpoint.pth> <NUM_GPUS>

# 导出 ONNX（通过 ONNXExporterWrapper，仅导出 backbone）
PYTHONPATH=. python tools/export_onnx.py --config <config> --ckpt <checkpoint.pth>

# 通过命令行覆盖任意配置项
PYTHONPATH=. python tools/train.py <config> --cfg-options train_dataloader.batch_size=64

# 代码风格检查（配置在 setup.cfg / .pre-commit-config.yaml）：yapf(pep8)、isort(行宽 79)、flake8
pre-commit run --all-files
```

`test/` 目录里是临时的 `__main__` 冒烟脚本（`test_tripletmodel.py`、`test_datsset_sampler.py`），
**不是** pytest 测试套件——直接用 `python test/<file>.py` 运行。注意 `test_tripletmodel.py` 已过时
（用了 `gt_label`/`.shape`，与当前模型已不匹配）。

## 架构

### 注册器 + 配置系统（核心机制）

一切都通过 MMEngine 的 Registry 由配置驱动。[mmengine_template/registry.py](mmengine_template/registry.py)
定义了一组本地注册器，它们继承自 MMEngine 的注册器，每个都带有 `locations=[...]` 参数，指向定义对应组件的模块。
**注册是自动完成的**：当配置设置了 `default_scope = 'mmengine_template'`
（在 [configs/_base_/default_runtime.py](configs/_base_/default_runtime.py) 中设置）时，MMEngine 会导入这些
`locations` 模块，从而触发 `@MODELS.register_module()` 等装饰器执行。

新增组件时由此带来的约束：
- 把它放到注册器 `locations` 指向的目录里（例如模型放 `mmengine_template/models`）。
- 必须被该包的 `__init__.py` 导入，装饰器才会执行。多个 `__init__.py`（`datasets/__init__.py`、
  `models/__init__.py`）会同时导入类**并**把它列进 `__all__`——按现有写法照做，并注意 `__all__` 有时并不完整
  （例如 `WireModel` 被导入了，却没出现在 `__all__` 里）。
- 在配置里用字符串 `type='YourClass'` 引用。其他 scope 的模块要加前缀，例如
  `type='mmcv.LoadImageFromFile'`、`type='AdamW'`（来自 MMEngine）。

`tools/train.py` / `tools/test.py` 是标准的 MMEngine 样板代码（`Runner.from_cfg(cfg)` 后调用
`.train()`/`.test()`）——一般无需改动。

### 数据流约定（与 OpenMMLab 不同）

本模板刻意**不**使用 `mmengine.structures.BaseDataElement`。每个数据集的 `__getitem__` 返回一个普通字典：

```python
{'inputs': <CHW tensor>, 'data_samples': {'label': int, 'img_path': str}}
```

经过 `default_collate` 后，模型收到的 `data_samples` 是一个**批量化后的字典**（例如
`data_samples['label']`），而不是样本列表。`RecognitionMetric.add` 同样读取
`data_samples[0]['embedding']` / `['label']`。新增数据集/模型/指标时要保持这种基于字典的结构。

### 模型（`models/`，全部继承 `mmengine.model.BaseModel`）

`forward(inputs, data_samples, mode)` 这个契约决定训练还是推理：
- `mode='loss'` → 返回 `{'loss': tensor}`（Runner 据此反向传播）。
- `mode='predict'` → 把结果挂到 `data_samples` 上并返回 `[data_samples]`（一个列表）。

三个任务模型，各自组合 `models/backbones` 里的骨干网络：
- **ArcFaceModel**（[arcface_model.py](mmengine_template/models/arcface_model.py)）——
  backbone 由 `MODELS.build(backbone_cfg)` 构建，可切换 ConvNeXt / DINOv3；对 embedding 做 L2 归一化。
- **TripletRecognizer**（[triplet_recognizer.py](mmengine_template/models/triplet_recognizer.py)）——
  ConvNeXt + `TripletLoss`，配 `SemiHardTripletSelector`（不够时回退到 `HardTripletSelector`）；要求每个 batch
  里同一类别有多个样本（见下面的采样器）。
- **WireModel**（[wire_model.py](mmengine_template/models/wire_model.py)）——
  `ConvNeXtModel` + `BCEWithLogitsLoss`；二分类。

`models/backbones/` 里的骨干网络：ConvNeXt（`convnext.py`，torchvision 预训练，带 `freeze_base` 选项）和
DINOv3（`dinov3.py`，导入时即通过 HuggingFace `transformers` 加载
`facebook/dinov3-vitb16-pretrain-lvd1689m`——导入该模块会触发模型下载）。

### 数据集与采样器（`datasets/`）

- **IndicatorLightDataset**（[indicator_light_dataset.py](mmengine_template/datasets/indicator_light_dataset.py)）
  ——读取一个标注 `.txt`，每行格式为 `相对路径 标签`；若标注文件不存在，会在首次运行时根据类别文件夹布局
  （`data_root/<class_id>/*.jpg`）**自动生成**该文件。
- **BalancedCategoryDataset**（`datasets/datasets.py`）——配合 per-type 采样器使用。
- **PerTypeBatchSampler**（[samplers/per_type_batch_sampler.py](mmengine_template/datasets/samplers/per_type_batch_sampler.py)）
  ——在每个"type"内为每个类别各取 `num_samples_per_class` 个样本组成 batch，从而让三元组选择有正负样本可选。
  依赖数据集 `data_list` 中存在 `data_info['type_name']`。使用 batch sampler 时，
  `train_dataloader.batch_size` 实际上会被忽略。

### 评估（`evaluation/`）

`RecognitionMetric`（[metrics.py](mmengine_template/evaluation/metrics.py)）继承的是 **`mmeval.BaseMetric`**
（不是 mmengine 的）。它基于余弦相似度计算**拒识率**（同类样本对低于阈值）和**误识率**（异类样本对高于阈值）；
汇总键 `overall = rejection + misrecognition` 是"越小越好"——与基础运行时里的
`CheckpointHook(rule='less', save_best='auto')` 相匹配。`mmengine_template/__init__.py` 用本地的 `Evaluator`
对 `runner.Evaluator` 做了 monkeypatch。

### 配置（`configs/`）

`configs/_base_/` 存放共享片段；顶层配置通过 `_base_ = '_base_/default_runtime.py'` 继承，并在内部定义
数据/模型/优化器/调度。当前在用的配置：`arcface_indicator_config.py`（ArcFace）、
`type_sampler_config.py`（TripletRecognizer + PerTypeBatchSampler）、`wire_config.py`（WireModel）。配置里
通常会定义 `image_size`、`train_root`/`val_root` 以及显式的 `work_dir`。

## 约定

- 注释、docstring 和日志消息以**中文**为主——编辑时请保持语言一致。
- 很多文件带有 `'''@Author ... @FilePath ...'''` 头部块（由编辑器扩展自动生成）；编辑时不要动它们。
- 新实验 = 新配置文件（不要在 Python 里硬编码路径/超参数）。产物输出到 `work_dirs/`。
