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

    每个 batch 来自**单个 type**（type 内 ``label`` 才唯一，跨 type 的相同
    ``label`` 并非同一类，故三元组只能在 type 内组装）。batch 采用 P-K 结构：
    在该 type 内随机抽 ``num_classes_per_class`` 个类别（``None`` 表示取全部
    类别），每类 ``num_samples_per_class`` 个样本，batch 大小固定为 ``P*K``。

    批次数量按各类样本数的**最大值**整除决定（``max(len)//K``）；样本数不足
    的少数类通过游标循环重洗有放回补齐，从而避免少数类把多数类样本浪费掉。
    不提供 ``drop_last``——不完整尾部始终丢弃。

    跨训练 epoch 的多样性：内层 ``DefaultSampler`` 的 ``epoch`` 会被
    ``DistSamplerSeedHook`` 每个 epoch 更新，本类在 ``__iter__`` 时读取它并
    并入随机种子，使每个训练 epoch 的批次组成与顺序都不同。
    """

    def __init__(self,
                 sampler,
                 batch_size=None,
                 num_samples_per_class=2,
                 num_classes_per_class=None,
                 epochs_per_type=1,
                 shuffle_types=False,
                 seed=None):
        self.sampler = sampler
        self.dataset = sampler.dataset
        self.seed = sync_random_seed() if seed is None else seed
        self.num_samples_per_class = num_samples_per_class
        self.num_classes_per_class = num_classes_per_class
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

    @staticmethod
    def _draw(bucket, k, rng):
        """从某类的游标缓冲里取 k 个下标，耗尽即重洗循环，实现少数类有放回补齐。"""
        picked = []
        while len(picked) < k:
            if bucket['cursor'] >= len(bucket['order']):
                rng.shuffle(bucket['order'])
                bucket['cursor'] = 0
            picked.append(bucket['order'][bucket['cursor']])
            bucket['cursor'] += 1
        return picked

    def _build_batches(self, rng):
        k = self.num_samples_per_class
        batches = {}
        for type_name, class_index in self.type_class_index.items():
            class_ids = sorted(class_index)
            pool = {}
            for label, indices in class_index.items():
                order = indices.copy()
                rng.shuffle(order)
                pool[label] = dict(order=order, cursor=0)
            num_classes = self.num_classes_per_class or len(class_ids)
            num_classes = min(num_classes, len(class_ids))
            batch_count = max(len(v) for v in class_index.values()) // k
            type_batches = []
            for _ in range(batch_count):
                chosen = rng.sample(class_ids, num_classes)
                batch = []
                for label in chosen:
                    batch.extend(self._draw(pool[label], k, rng))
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
            count += max(len(indices) for indices in class_index.values()
                         ) // self.num_samples_per_class
        return count * self.epochs_per_type
