from types import SimpleNamespace

from mmengine_template.datasets.samplers.per_type_batch_sampler import \
    PerTypeBatchSampler


def test_batches_have_expected_samples_per_class():
    data_list = []
    for type_name in ('A', 'B'):
        for label in (0, 1):
            for _ in range(4):
                data_list.append(dict(type_name=type_name, label=label))
    sampler = SimpleNamespace(dataset=SimpleNamespace(data_list=data_list))

    batch_sampler = PerTypeBatchSampler(
        sampler=sampler, batch_size=None, num_samples_per_class=2, seed=0)
    batches = list(batch_sampler)

    assert batches
    assert all(len(batch) == 4 for batch in batches)
    assert len(batch_sampler) == len(batches)
