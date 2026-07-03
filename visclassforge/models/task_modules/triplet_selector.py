import torch

from visclassforge.registry import TASK_UTILS


@TASK_UTILS.register_module()
class TripletSelector:
    """支持半难与硬负样本策略的三元组选择器。"""

    def __init__(self, margin=0.5, strategy='semihard', max_triplets=None):
        if strategy not in ('semihard', 'hard'):
            raise ValueError(f'不支持的三元组策略: {strategy}')
        self.margin = margin
        self.strategy = strategy
        self.max_triplets = max_triplets
        self.last_stats = self._empty_stats()

    def _empty_stats(self):
        return dict(
            positive_pairs=0,
            selected_triplets=0,
            semihard_selected=0,
            hard_selected=0,
            fallback_selected=0,
            easy_skipped=0,
            no_negative=0,
        )

    def __call__(self, embeddings, labels):
        self.last_stats = self._empty_stats()
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        distances = torch.cdist(embeddings, embeddings, p=2).clamp(min=0.0)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
        same_label.fill_diagonal_(False)

        triplets = []
        for anchor in range(embeddings.size(0)):
            positives = torch.where(same_label[anchor])[0].tolist()
            for positive in (index for index in positives if index > anchor):
                self.last_stats['positive_pairs'] += 1
                negative_mask = ~same_label[anchor]
                negative_mask[anchor] = False
                negatives = self._select_negatives(
                    distances[anchor, positive], distances[anchor],
                    negative_mask, embeddings.size(0))
                for negative in negatives:
                    triplets.append((anchor, positive, int(negative)))
                    self.last_stats['selected_triplets'] += 1
                    if (self.max_triplets is not None
                            and len(triplets) >= self.max_triplets):
                        return triplets[:self.max_triplets]
        return triplets

    def _select_negatives(self, positive_distance, distances, negative_mask,
                          batch_size):
        if self.strategy == 'semihard':
            valid = negative_mask & (distances > positive_distance) & (
                distances < positive_distance + self.margin)
            indices = torch.where(valid)[0]
            if indices.numel() > 0:
                self.last_stats['semihard_selected'] += int(indices.numel())
            if indices.numel() < batch_size // 4:
                indices = torch.where(
                    negative_mask & (distances < positive_distance))[0]
                if indices.numel() > 0:
                    self.last_stats['hard_selected'] += int(indices.numel())
        else:
            indices = torch.where(
                negative_mask & (distances < positive_distance))[0]
            if indices.numel() > 0:
                self.last_stats['hard_selected'] += int(indices.numel())

        if indices.numel() == 0:
            loss_positive = distances < positive_distance + self.margin
            candidates = torch.where(negative_mask & loss_positive)[0]
            if candidates.numel() == 0:
                if torch.where(negative_mask)[0].numel() == 0:
                    self.last_stats['no_negative'] += 1
                else:
                    self.last_stats['easy_skipped'] += 1
                return []
            order = torch.argsort(distances[candidates])[:2]
            indices = candidates[order]
            self.last_stats['fallback_selected'] += int(indices.numel())
        return indices.tolist()
