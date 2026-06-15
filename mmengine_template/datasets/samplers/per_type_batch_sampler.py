import random
from collections import defaultdict

from mmengine.dist import sync_random_seed
from torch.utils.data import Sampler

from mmengine_template.registry import SAMPLERS


@SAMPLERS.register_module()
class PerTypeBatchSampler(Sampler):
    """在同一 type 内按类别均衡组装 batch。"""

    def __init__(self,
                 sampler,
                 batch_size=None,
                 num_samples_per_class=2,
                 epochs_per_type=1,
                 shuffle_types=False,
                 drop_last=False,
                 seed=None):
        self.sampler = sampler
        self.dataset = sampler.dataset
        self.seed = sync_random_seed() if seed is None else seed
        self.num_samples_per_class = num_samples_per_class
        self.epochs_per_type = epochs_per_type
        self.shuffle_types = shuffle_types
        self.drop_last = drop_last
        self.type_class_index = self._build_type_class_index()

    def _build_type_class_index(self):
        index = defaultdict(lambda: defaultdict(list))
        for sample_index, data_info in enumerate(self.dataset.data_list):
            index[data_info['type_name']][data_info['label']].append(
                sample_index)
        return index

    def _build_batches(self, epoch):
        rng = random.Random(self.seed + epoch)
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
        for epoch in range(self.epochs_per_type):
            rng = random.Random(self.seed + epoch)
            batches = self._build_batches(epoch)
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
