import torch

from visclassforge.models.task_modules.triplet_selector import TripletSelector


def _toy_batch():
    embeddings = torch.tensor([
        [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
        [5.0, 5.0], [5.1, 5.0], [5.0, 5.1],
    ])
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    return embeddings, labels


def test_anchor_positive_pairs_are_unique():
    triplets = TripletSelector(margin=1.0, strategy='hard')(*_toy_batch())
    pairs = [(anchor, positive) for anchor, positive, _ in triplets]

    assert all(anchor < positive for anchor, positive in pairs)
    assert len(triplets) == len(set(triplets))


def test_semihard_triplets_have_valid_labels():
    embeddings, labels = _toy_batch()
    triplets = TripletSelector(
        margin=1.0, strategy='semihard')(embeddings, labels)

    for anchor, positive, negative in triplets:
        assert labels[anchor] == labels[positive]
        assert labels[anchor] != labels[negative]


def test_easy_negative_fallback_skips_zero_loss_triplets():
    embeddings = torch.tensor([[1.0, 0.0], [0.99, 0.01], [-1.0, 0.0]])
    labels = torch.tensor([0, 0, 1])
    selector = TripletSelector(margin=0.1, strategy='semihard')

    triplets = selector(embeddings, labels)

    assert triplets == []
    assert selector.last_stats['positive_pairs'] == 1
    assert selector.last_stats['easy_skipped'] == 1
    assert selector.last_stats['selected_triplets'] == 0


def test_selector_records_mining_statistics():
    embeddings = torch.tensor([
        [1.0, 0.0],
        [0.8, 0.2],
        [0.7, 0.3],
        [-1.0, 0.0],
    ])
    labels = torch.tensor([0, 0, 1, 1])
    selector = TripletSelector(margin=0.5, strategy='semihard')

    selector(embeddings, labels)

    assert selector.last_stats['positive_pairs'] == 2
    assert selector.last_stats['selected_triplets'] > 0
    assert selector.last_stats['semihard_selected'] > 0
