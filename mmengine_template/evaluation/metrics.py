from typing import Dict, List

import torch
from mmeval import BaseMetric

from mmengine_template.registry import METRICS


@METRICS.register_module()
class RecognitionMetric(BaseMetric):
    """基于余弦相似度的识别指标（全局按 type 分组配对）。

    拒识率：同类样本对的余弦相似度 **低于** 阈值（应判为同类却被拒）。
    误识率：异类样本对的余弦相似度 **高于** 阈值（不同类却被误收）。

    与按 batch 配对的旧实现不同，本类累积**整个验证集**每个样本的
    ``embedding / label / type_name``，在 ``compute_metric`` 阶段先按
    ``type_name`` 分组，组内再按 ``label`` 计算**全部**同类/异类对。这样：

    - 指标与 batch 切分无关、可复现、覆盖全部相关样本对；
    - 正确处理 ``label`` 跨 type 复用（分组后 label 在 type 内才唯一），
      因此验证集**无需**特殊的 batch sampler，普通 ``DefaultSampler`` 即可。

    embedding 在比较前统一做 L2 归一化，使阈值始终是余弦语义（与模型是否
    自带归一化解耦）。每个样本对只在上三角统计一次，避免重复计数。

    参数:
        similarity_threshold: 余弦相似度阈值，默认 0.5。
    """

    def __init__(self, similarity_threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.similarity_threshold = similarity_threshold

    def add(self, data_batch: Dict, data_samples: List[Dict]):
        """累积单个批次的样本级数据（embedding / label / type_name）。"""
        batch = data_samples[0]
        embeddings = torch.nn.functional.normalize(
            batch['embedding'].detach().float(), p=2, dim=1).cpu()
        labels = torch.as_tensor(batch['label']).reshape(-1).tolist()
        type_names = batch['type_name']
        if isinstance(type_names, str):  # 单样本批次的兜底
            type_names = [type_names]
        self._results.append(
            dict(embeddings=embeddings, labels=labels,
                 type_names=list(type_names)))

    def _count_pairs(self, embeddings: torch.Tensor,
                     labels: torch.Tensor) -> Dict:
        """对一个 type 分组内的样本，统计同类/异类对及越界数。"""
        n = embeddings.shape[0]
        sim = torch.matmul(embeddings, embeddings.T)
        # 只取上三角（i < j），每对统计一次
        triu = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & triu
        diff = triu & ~same
        rejections = ((sim < self.similarity_threshold) & same).sum().item()
        misrecognitions = ((sim > self.similarity_threshold)
                           & diff).sum().item()
        return dict(
            num_same_pairs=int(same.sum().item()),
            num_different_pairs=int(diff.sum().item()),
            num_rejections=int(rejections),
            num_misrecognitions=int(misrecognitions))

    def compute_metric(self, results: List[Dict]) -> Dict:
        """汇总全部样本，按 type 分组计算整体拒识率/误识率。"""
        if not results:
            return dict(overall=0.0, overall_rejection_rate=0.0,
                        overall_misrecognition_rate=0.0, total_samples=0,
                        total_same_pairs=0, total_different_pairs=0)

        embeddings = torch.cat([r['embeddings'] for r in results], dim=0)
        labels = [lab for r in results for lab in r['labels']]
        type_names = [tn for r in results for tn in r['type_names']]
        total_samples = embeddings.shape[0]

        # 按 type 分组样本下标
        groups: Dict[str, List[int]] = {}
        for index, type_name in enumerate(type_names):
            groups.setdefault(type_name, []).append(index)

        total = dict(num_same_pairs=0, num_different_pairs=0,
                     num_rejections=0, num_misrecognitions=0)
        for indices in groups.values():
            if len(indices) < 2:
                continue
            sub_emb = embeddings[indices]
            sub_lab = torch.tensor([labels[i] for i in indices])
            counts = self._count_pairs(sub_emb, sub_lab)
            for key in total:
                total[key] += counts[key]

        same = total['num_same_pairs']
        diff = total['num_different_pairs']
        rejection_rate = total['num_rejections'] / same if same else 0.0
        misrecognition_rate = (
            total['num_misrecognitions'] / diff if diff else 0.0)

        return dict(
            overall=rejection_rate + misrecognition_rate,
            overall_rejection_rate=rejection_rate,
            overall_misrecognition_rate=misrecognition_rate,
            total_samples=total_samples,
            total_same_pairs=same,
            total_different_pairs=diff)
