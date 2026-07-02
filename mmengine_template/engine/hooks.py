"""This module is used to implement and register the custom Hooks.

The default implementation only does the register process. Users need to rename
the ``CustomHook`` to the real name of the hook and implement it.
"""

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from mmengine_template.registry import HOOKS


@HOOKS.register_module()
class CustomHook(Hook):
    """Subclass of `mmengine.Hook`.

    Warning:
        The class attribute ``priority`` will influence the excutation sequence
        of other hooks.
    """
    priority = 'NORMAL'
    ...


@HOOKS.register_module()
class DynamicMarginHook(Hook):
    """按 epoch 线性调整三元组 margin（课程式难度递增）。

    triplet 训练常见的"饥饿"问题：固定 margin 下模型很快满足约束，loss 归零、
    semihard 选不到违反样本、梯度消失。让 margin 随训练从 ``start_margin`` 爬到
    ``end_margin``，模型变强时约束同步变难，始终保有可学的三元组。

    每个训练 epoch 开始时，把当前 margin 同步写到模型的 ``loss_fn`` 与两个三元组
    选择器（``triplet_selector`` / ``triplet_selector_hard``）上。

    参数:
        start_margin: 起始 margin（epoch <= begin_epoch 时使用）。
        end_margin: 终止 margin（epoch >= end_epoch 时使用）。
        begin_epoch: 开始爬升的 epoch（0 基）。
        end_epoch: 到达 end_margin 的 epoch；None 表示 ``runner.max_epochs``。
    """
    priority = 'NORMAL'

    def __init__(self, start_margin, end_margin, begin_epoch=0,
                 end_epoch=None):
        self.start_margin = start_margin
        self.end_margin = end_margin
        self.begin_epoch = begin_epoch
        self.end_epoch = end_epoch

    def _current_margin(self, epoch, max_epochs):
        end = self.end_epoch if self.end_epoch is not None else max_epochs
        if epoch <= self.begin_epoch:
            return self.start_margin
        if epoch >= end:
            return self.end_margin
        ratio = (epoch - self.begin_epoch) / max(end - self.begin_epoch, 1)
        return self.start_margin + ratio * (self.end_margin - self.start_margin)

    def _apply(self, model, margin):
        if is_model_wrapper(model):
            model = model.module
        for name in ('loss_fn', 'triplet_selector', 'triplet_selector_hard'):
            module = getattr(model, name, None)
            if module is not None and hasattr(module, 'margin'):
                module.margin = margin

    def before_train_epoch(self, runner):
        margin = self._current_margin(runner.epoch, runner.max_epochs)
        self._apply(runner.model, margin)
        runner.logger.info(
            f'[DynamicMarginHook] epoch {runner.epoch + 1} margin -> '
            f'{margin:.3f}')
