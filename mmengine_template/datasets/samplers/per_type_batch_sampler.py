import random
from collections import defaultdict

from mmengine.dist import sync_random_seed
from torch.utils.data import Sampler

from mmengine_template.registry import SAMPLERS


@SAMPLERS.register_module()
class PerTypeBatchSampler(Sampler):
    """在同一 type 内按类别均衡组装 batch。

    作为 dataloader 的 ``batch_sampler`` 使用，MMEngine 会以
    ``default_args=dict(sampler=..., batch_size=...)`` 构建本类，因此通过
    ``sampler.dataset`` 取数据集；``batch_size`` 由类数与
    ``num_samples_per_class`` 自行决定，传入值忽略。

    每个 batch 固定包含某个 type 下所有类别、每类 ``num_samples_per_class``
    个样本。由于批次大小取各类样本数的最小值整除，无法再用尾部样本拼出一个
    类别均衡的批次，故不提供 ``drop_last``——不完整的尾部始终丢弃。

    跨训练 epoch 的多样性：内层 ``DefaultSampler`` 的 ``epoch`` 会被
    ``DistSamplerSeedHook`` 每个 epoch 更新，本类在 ``__iter__`` 时读取它并
    并入随机种子，使每个训练 epoch 的批次组成与顺序都不同。
    """

    def __init__(self,
                 sampler,
                 batch_size=None,
                 num_samples_per_class=2,
                 epochs_per_type=1,
                 shuffle_types=False,
                 seed=None):
        self.sampler = sampler
        self.dataset = sampler.dataset
        self.seed = sync_random_seed() if seed is None else seed
        self.num_samples_per_class = num_samples_per_class
        self.epochs_per_type = epochs_per_type
        self.shuffle_types = shuffle_types
        self._epoch = 0
        self.type_class_index = self._build_type_class_index()

    def set_epoch(self, epoch):
        """供直接调用时同步训练 epoch；作为 batch_sampler 时由 __iter__ 读取
        内层 sampler.epoch，本方法是兜底。"""
        self._epoch = epoch

    def _current_epoch(self):
        epoch = getattr(self.sampler, 'epoch', None)
        return self._epoch if epoch is None else epoch

    def _build_type_class_index(self):
        index = defaultdict(lambda: defaultdict(list))
        for sample_index, data_info in enumerate(self.dataset.data_list):
            index[data_info['type_name']][data_info['label']].append(
                sample_index)
        return index

    def _build_batches(self, rng):
        batches = {}
        for type_name, class_index in self.type_class_index.items():
            class_ids = sorted(class_index)
            shuffled = {label: indices.copy()
                        for label, indices in class_index.items()}
            for indices in shuffled.values():
                rng.shuffle(indices)
            batch_count = min(len(indices) for indices in shuffled.values())
            batch_count //= self.num_samples_per_class
            type_batches = []
            for batch_index in range(batch_count):
                batch = []
                start = batch_index * self.num_samples_per_class
                end = start + self.num_samples_per_class
                for label in class_ids:
                    batch.extend(shuffled[label][start:end])
                rng.shuffle(batch)
                type_batches.append(batch)
            batches[type_name] = type_batches
        return batches

    def __iter__(self):
        base_epoch = self._current_epoch()
        for inner_epoch in range(self.epochs_per_type):
            rng = random.Random(self.seed + base_epoch * 1_000_003 + inner_epoch)
            batches = self._build_batches(rng)
            type_order = list(batches)
            if self.shuffle_types:
                rng.shuffle(type_order)
            for type_name in type_order:
                order = list(range(len(batches[type_name])))
                rng.shuffle(order)
                for batch_index in order:
                    yield batches[type_name][batch_index]

    def __len__(self):
        count = 0
        for class_index in self.type_class_index.values():
            count += min(len(indices) for indices in class_index.values()
                         ) // self.num_samples_per_class
        return count * self.epochs_per_type
