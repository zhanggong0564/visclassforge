'''
@Author       : gongzhang4
@Date         : 2025-09-10 15:22:58
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-13 20:10:05
@FilePath     : per_type_batch_sampler.py
@Description  :
'''

import os
import random
from collections import defaultdict
from mmengine.dataset import DefaultSampler
from torch.utils.data.sampler import Sampler
from mmengine_template.registry import SAMPLERS
from mmengine.dist import get_dist_info, sync_random_seed


@SAMPLERS.register_module()
class PerTypeBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        num_samples_per_class=2,
        epochs_per_type=1,
        shuffle_types=False,
        drop_last=False,
        seed=None,
        batch_size=None,
    ):
        if seed is None:
            seed = sync_random_seed()
        self.seed = seed
        self.dataset = dataset
        self.num_samples_per_class = num_samples_per_class
        self.epochs_per_type = epochs_per_type
        self.shuffle_types = shuffle_types
        self.drop_last = drop_last
        self.batch_size = batch_size
        self.type_class_index = self._build_type_class_index()
        self.type_batches = self._precompute_type_batches()

    def _build_type_class_index(self):
        type_class_index = defaultdict(lambda: defaultdict(list))
        for idx, data_info in enumerate(self.dataset.data_list):
            type_class_index[data_info['type_name']][data_info['label']].append(idx)
        return type_class_index

    def _precompute_type_batches(self):
        type_batches = {}
        for type_name, class_index in self.type_class_index.items():
            class_ids = list(class_index.keys())
            num_classes = len(class_ids)
            batch_size = num_classes * self.num_samples_per_class  # 2x3=6
            self.batch_size = batch_size
            shuffle_index = {cls: index.copy() for cls, index in class_index.items()}
            for indices in shuffle_index.values():
                random.shuffle(indices)
            min_samples = min(len(indices) for indices in shuffle_index.values())  # 6
            max_batches = min_samples // self.num_samples_per_class  # 3
            batches = []
            for b in range(max_batches):
                batch = []
                for cls in class_ids:
                    start_indx = b * self.num_samples_per_class
                    end_indx = (b + 1) * self.num_samples_per_class
                    batch.extend(shuffle_index[cls][start_indx:end_indx])
                random.shuffle(batch)
                batches.append(batch)
            if not self.drop_last and max_batches > 0:
                remaining_batch = []
                for cls in class_ids:
                    start_idx = max_batches * self.num_samples_per_class
                    remaining = shuffle_index[cls][start_idx:]
                    if len(remaining) >= self.num_samples_per_class:
                        remaining_batch.extend(remaining[: self.num_samples_per_class])
                if len(remaining_batch) == batch_size:
                    random.shuffle(remaining_batch)
                    batches.append(remaining_batch)
            type_batches[type_name] = batches
        return type_batches

    def __iter__(self):
        type_order = list(self.type_class_index.keys())
        if self.shuffle_types:
            random.shuffle(type_order)
        for _ in range(self.epochs_per_type):
            for type_name in type_order:
                batch_indices = list(range(len(self.type_batches[type_name])))
                random.shuffle(batch_indices)
                for idx in batch_indices:
                    yield self.type_batches[type_name][idx]

    def __len__(self):
        num_batches = sum(len(batches) for batches in self.type_batches.values())
        # num_batches = 0
        # for type_name in self.type_batches.keys():
        #     num_batches += len(sum(self.type_batches[type_name],[]))
        return num_batches * self.epochs_per_type
