# Repository Guidelines

## 项目结构与模块组织

VisClassForge 是基于 MMEngine 模板演进出的视觉分类 / 特征模型训练项目，当前主要服务指示灯与线缆识别。核心代码位于 `visclassforge/`：`datasets/` 放数据集、变换与采样器，`models/` 放 ArcFace、Triplet、Wire 模型、backbone、loss 和任务模块，`engine/` 放优化器、hook 与调度器，`evaluation/` 放指标。注意部分模板占位文件仍存在，例如 `models/model.py`、`infer/inference.py`，不要默认它们代表真实业务路径。实验配置位于 `configs/`，公共片段在 `configs/_base_/`；入口脚本在 `tools/`；辅助数据脚本在 `script/` 与 `scripts/`；产物输出到 `work_dirs/`。

## 构建、测试与开发命令

安装依赖前，请先按环境安装合适版本的 PyTorch。日常开发以源码就地运行为主，直接调用 `tools/*.py` 时必须设置 `PYTHONPATH=.`；`tools/*.sh` 会自动处理：

```bash
pip install -U openmim
mim install mmengine "mmcv>=2.0.0"
pip install mmeval transformers
PYTHONPATH=. python tools/train.py configs/arcface_indicator_config.py --amp --resume
PYTHONPATH=. python tools/test.py <config> <checkpoint.pth> --out results.pkl
bash tools/dist_train.sh configs/arcface_indicator_config.py <NUM_GPUS>
PYTHONPATH=. python tools/export_onnx.py --config <config> --ckpt <checkpoint.pth>
PYTHONPATH=. python tools/train.py <config> --cfg-options train_dataloader.batch_size=64
pre-commit run --all-files
```

使用 `--cfg-options key=value` 覆盖 MMEngine 配置字段，避免为临时实验修改配置文件。

## 代码风格与命名约定

遵循 Python 3.7+ 与 OpenMMLab 注册器风格。新增组件放入对应 `visclassforge/` 子包，并确保被该包的 `__init__.py` 导入，使 `@MODELS.register_module()` 等装饰器生效；配置里用 `type='YourClass'` 引用。文件、函数和配置变量使用 `snake_case`，类使用 `PascalCase`。格式化规则见 `setup.cfg`：YAPF 基于 `pep8`，isort 行宽为 `79`。注释、docstring 和日志消息以中文为主；保留已有 `@Author` 头部块。

## 测试指南

`test/` 中既有 pytest 风格用例，也有临时 `__main__` 冒烟脚本。优先为新配置、数据集行为、loss、metric 和模型 forward 逻辑补充轻量测试；能被 pytest 收集的用例运行 `PYTHONPATH=. pytest test`，单文件冒烟脚本用 `PYTHONPATH=. python test/<file>.py`。涉及 GPU、checkpoint 或耗时训练时，在 PR 中记录实际 smoke command。注意 `test_tripletmodel.py` 可能与当前模型接口不完全匹配，修改前先核对。

## 架构与数据约定

项目由 MMEngine Registry 和配置驱动，默认 scope 为 `visclassforge`。数据集 `__getitem__` 返回普通字典：`{'inputs': <CHW tensor>, 'data_samples': {'label': int, 'img_path': str}}`；经过 collate 后，模型收到的是批量化字典而非 `BaseDataElement` 列表。模型遵循 `forward(inputs, data_samples, mode)`：`mode='loss'` 返回 loss 字典，`mode='predict'` 返回挂载预测结果的样本列表。Triplet 训练依赖 per-type sampler 保证 batch 内正负样本结构。

## 提交与 Pull Request 规范

近期提交使用 Conventional Commits，例如 `feat(config): ...`、`fix(service): ...`、`refactor(service): ...`、`update(config): ...`。提交信息保持 `type(scope): summary` 格式，scope 应尽量聚焦。PR 需说明修改动机、涉及的配置或脚本、测试命令与结果、关联 issue，以及相关训练/评估指标。若变更影响 demo、聚类图或数据检查输出，请附截图或可视化产物。

## 安全与配置提示

不要提交数据集、checkpoint、密钥或大型 `work_dirs/` 产物。配置中的本地路径应便于通过 `--cfg-options` 覆盖；可复现实验优先使用相对项目路径。
