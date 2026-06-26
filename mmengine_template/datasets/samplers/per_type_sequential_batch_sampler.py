from collections import defaultdict

from torch.utils.data import Sampler

from mmengine_template.registry import SAMPLERS


@SAMPLERS.register_module()
class PerTypeSequentialBatchSampler(Sampler):
    """验证 / 测试用的 batch sampler：按 type 分组后顺序切块。

    作为 dataloader 的 ``batch_sampler`` 使用，通过 ``sampler.dataset`` 取数据集。

    与训练用的 ``PerTypeBatchSampler`` 不同，本类**不做类别均衡、不丢尾、
    不重洗**：每个 batch 仍只含**单个 type**，但覆盖该 type 的全部样本。这样
    ``RecognitionMetric`` 的 batch 内配对就不会把跨 type 的相同 ``label`` 误判
    为同类对，同时保证所有验证样本都被评估。

    数据集 ``data_list`` 通常已按类别分组（``scan_data_root`` 逐类扫描），故顺序
    切块天然让同类样本相邻，有利于拒识率的成对计算。
    """

    def __init__(self, sampler, batch_size=32, **kwargs):
        self.sampler = sampler
        self.dataset = sampler.dataset
        self.batch_size = batch_size
        self.type_index = self._build_type_index()

    def _build_type_index(self):
        index = defaultdict(list)
        for sample_index, data_info in enumerate(self.dataset.data_list):
            index[data_info['type_name']].append(sample_index)
        return index

    def __iter__(self):
        for type_name in sorted(self.type_index):
            indices = self.type_index[type_name]
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]

    def __len__(self):
        count = 0
        for indices in self.type_index.values():
            count += (len(indices) + self.batch_size - 1) // self.batch_size
        return count
