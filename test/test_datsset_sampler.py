from types import SimpleNamespace

from mmengine_template.datasets.samplers.per_type_batch_sampler import \
    PerTypeBatchSampler
from mmengine_template.datasets.samplers.per_type_sequential_batch_sampler \
    import PerTypeSequentialBatchSampler


def _make_sampler(data_list):
    return SimpleNamespace(dataset=SimpleNamespace(data_list=data_list))


def test_batches_have_expected_samples_per_class():
    data_list = []
    for type_name in ('A', 'B'):
        for label in (0, 1):
            for _ in range(4):
                data_list.append(dict(type_name=type_name, label=label))

    batch_sampler = PerTypeBatchSampler(
        sampler=_make_sampler(data_list),
        batch_size=None,
        num_samples_per_class=2,
        seed=0)
    batches = list(batch_sampler)

    assert batches
    assert all(len(batch) == 4 for batch in batches)
    assert len(batch_sampler) == len(batches)


def test_minority_class_is_oversampled_to_cover_majority():
    # 类别不均衡：每个 type 内 label 0 有 2 个、label 1 有 6 个。
    # 批次数按最大类 6//2=3 决定，少数类被有放回补齐，多数类不再被浪费。
    data_list = []
    for type_name in ('A', 'B'):
        data_list += [dict(type_name=type_name, label=0) for _ in range(2)]
        data_list += [dict(type_name=type_name, label=1) for _ in range(6)]

    batch_sampler = PerTypeBatchSampler(
        sampler=_make_sampler(data_list),
        num_samples_per_class=2,
        seed=0)
    batches = list(batch_sampler)

    assert len(batches) == 6  # 2 个 type，各 3 个 batch
    assert all(len(batch) == 4 for batch in batches)
    assert len(batch_sampler) == len(batches)


def test_num_classes_per_class_controls_batch_size():
    data_list = []
    for label in range(4):
        for _ in range(4):
            data_list.append(dict(type_name='A', label=label))

    batch_sampler = PerTypeBatchSampler(
        sampler=_make_sampler(data_list),
        num_samples_per_class=2,
        num_classes_per_class=2,
        seed=0)
    batches = list(batch_sampler)

    # P=2, K=2 -> 每个 batch 4 个样本，且最多来自 2 个类别。
    assert all(len(batch) == 4 for batch in batches)
    for batch in batches:
        labels = {data_list[i]['label'] for i in batch}
        assert len(labels) <= 2


def test_sequential_sampler_covers_all_and_isolates_types():
    data_list = []
    for type_name in ('A', 'B'):
        for label in (0, 1):
            for _ in range(5):
                data_list.append(dict(type_name=type_name, label=label))

    batch_sampler = PerTypeSequentialBatchSampler(
        sampler=_make_sampler(data_list), batch_size=4)
    batches = list(batch_sampler)

    # 覆盖全部样本，无丢尾。
    seen = [i for batch in batches for i in batch]
    assert sorted(seen) == list(range(len(data_list)))
    # 每个 batch 只含单个 type。
    for batch in batches:
        types = {data_list[i]['type_name'] for i in batch}
        assert len(types) == 1
    assert len(batch_sampler) == len(batches)


if __name__ == '__main__':
    test_batches_have_expected_samples_per_class()
    test_minority_class_is_oversampled_to_cover_majority()
    test_num_classes_per_class_controls_batch_size()
    test_sequential_sampler_covers_all_and_isolates_types()
    print('all sampler smoke tests passed')
