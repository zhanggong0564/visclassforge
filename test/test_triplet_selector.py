import torch

from mmengine_template.models.task_modules.triplet_selector import TripletSelector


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
