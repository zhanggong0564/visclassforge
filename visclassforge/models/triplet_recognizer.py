from collections import deque

import torch
from mmengine.model import BaseModel
from .losses import TripletLoss
from visclassforge.registry import MODELS, TASK_UTILS


@MODELS.register_module()
class TripletRecognizer(BaseModel):
    """三元组识别模型，整合骨干网络、三元组选择器和损失函数"""

    def __init__(self,
                 backbone_cfg,
                 loss_cfg,
                 triplet_selector_cfg,
                 memory_bank_size=0,
                 memory_triplets_per_pair=2,
                 memory_use_if_triplets_below=3,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        # 初始化组件
        self.backbone = MODELS.build(backbone_cfg)
        self.loss_fn = TripletLoss(**loss_cfg)
        self.triplet_selector = TASK_UTILS.build(triplet_selector_cfg)
        hard_cfg = dict(triplet_selector_cfg)
        hard_cfg['strategy'] = 'hard'
        self.triplet_selector_hard = TASK_UTILS.build(hard_cfg)
        self.memory_bank_size = memory_bank_size
        self.memory_triplets_per_pair = memory_triplets_per_pair
        self.memory_use_if_triplets_below = memory_use_if_triplets_below
        self.memory_bank = {}

    def _mining_stats(self,
                      selector,
                      device,
                      hard_fallback_used=False,
                      memory_selected=0):
        stats = getattr(selector, 'last_stats', {})
        outputs = {
            'triplet_hard_fallback_used':
            torch.tensor(float(hard_fallback_used), device=device),
            'triplet_memory_selected':
            torch.tensor(float(memory_selected), device=device),
            'triplet_memory_size':
            torch.tensor(float(self._memory_size()), device=device),
        }
        for name, value in stats.items():
            outputs[f'triplet_{name}'] = torch.tensor(
                float(value), device=device)
        if 'selected_triplets' in stats:
            outputs['triplet_count'] = torch.tensor(
                float(stats['selected_triplets'] + memory_selected),
                device=device)
        return outputs

    def _memory_size(self):
        return sum(len(bucket) for bucket in self.memory_bank.values())

    def _memory_bucket(self, type_name):
        type_name = str(type_name)
        if type_name not in self.memory_bank:
            self.memory_bank[type_name] = deque(maxlen=self.memory_bank_size)
        return self.memory_bank[type_name]

    def _type_names(self, data_samples, batch_size):
        type_names = data_samples.get('type_name')
        if type_names is None:
            return None
        if isinstance(type_names, str):
            return [type_names] * batch_size
        return list(type_names)

    def _append_memory(self, embeddings, labels, type_names):
        if self.memory_bank_size <= 0 or type_names is None:
            return
        detached = torch.nn.functional.normalize(
            embeddings.detach(), p=2, dim=1).cpu()
        for embedding, label, type_name in zip(detached, labels.tolist(),
                                              type_names):
            self._memory_bucket(type_name).append((int(label), embedding))

    def _memory_triplets(self, embeddings, labels, type_names):
        if (self.memory_bank_size <= 0 or type_names is None
                or self.memory_triplets_per_pair <= 0):
            return []

        normalized = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
        same_label.fill_diagonal_(False)
        triplets = []
        cache = {}
        for anchor in range(embeddings.size(0)):
            positives = torch.where(same_label[anchor])[0].tolist()
            for positive in (index for index in positives if index > anchor):
                type_name = str(type_names[anchor])
                if type_name not in cache:
                    bucket = self.memory_bank.get(type_name, [])
                    if bucket:
                        memory_labels, memory_embeddings = zip(*bucket)
                        cache[type_name] = (
                            torch.tensor(
                                memory_labels,
                                device=embeddings.device,
                                dtype=labels.dtype),
                            torch.stack(memory_embeddings).to(
                                embeddings.device, dtype=embeddings.dtype),
                        )
                    else:
                        cache[type_name] = None
                if cache[type_name] is None:
                    continue
                memory_labels, memory_embeddings = cache[type_name]
                positive_distance = torch.dist(
                    normalized[anchor], normalized[positive], p=2)
                negative_distances = torch.norm(
                    normalized[anchor].unsqueeze(0) - memory_embeddings,
                    p=2,
                    dim=1)
                valid = (memory_labels != labels[anchor]) & (
                    negative_distances < positive_distance + self.loss_fn.margin)
                valid_indices = torch.where(valid)[0]
                if valid_indices.numel() == 0:
                    continue
                order = torch.argsort(negative_distances[valid_indices])
                selected = valid_indices[order[:self.memory_triplets_per_pair]]
                for negative_embedding in memory_embeddings[selected]:
                    triplets.append((anchor, positive, negative_embedding))
        return triplets

    def forward(self, inputs, data_samples, mode='loss'):
        """
        前向传播

        参数:
            inputs: 输入图像张量，形状 [B, C, H, W]
            data_samples: 包含标签等信息的数据样本
            mode: 模式，'loss' 或 'predict'
        """
        if mode == 'loss':
            # 训练模式：计算损失
            embeddings = self.backbone(inputs)
            labels = torch.as_tensor(
                data_samples['label'], device=inputs.device)
            type_names = self._type_names(data_samples, embeddings.size(0))

            # 选择半难三元组
            triplets = self.triplet_selector(embeddings, labels)
            stats_selector = self.triplet_selector
            hard_fallback_used = False

            if len(triplets) < 3:
                # 如果没有三元组，返回零损失
                triplets = self.triplet_selector_hard(embeddings, labels)
                stats_selector = self.triplet_selector_hard
                hard_fallback_used = True

            if len(triplets) < self.memory_use_if_triplets_below:
                memory_triplets = self._memory_triplets(embeddings, labels,
                                                        type_names)
            else:
                memory_triplets = []
            memory_selected = len(memory_triplets)

            if len(triplets) == 0 and memory_selected == 0:
                # 如果没有三元组，返回零损失
                loss = embeddings.sum() * 0.0
                self._append_memory(embeddings, labels, type_names)
                outputs = {'loss': loss}
                outputs.update(
                    self._mining_stats(
                        stats_selector,
                        inputs.device,
                        hard_fallback_used=hard_fallback_used,
                        memory_selected=memory_selected))
                return outputs

            anchors = [embeddings[i] for i, _, _ in triplets]
            positives = [embeddings[j] for _, j, _ in triplets]
            negatives = [embeddings[k] for _, _, k in triplets]
            for anchor, positive, negative in memory_triplets:
                anchors.append(embeddings[anchor])
                positives.append(embeddings[positive])
                negatives.append(negative)

            # 提取三元组嵌入
            anchor_emb = torch.stack(anchors)
            positive_emb = torch.stack(positives)
            negative_emb = torch.stack(negatives)

            # 计算损失
            loss = self.loss_fn(anchor_emb, positive_emb, negative_emb)
            self._append_memory(embeddings, labels, type_names)
            outputs = {'loss': loss}
            outputs.update(
                self._mining_stats(
                    stats_selector,
                    inputs.device,
                    hard_fallback_used=hard_fallback_used,
                    memory_selected=memory_selected))
            return outputs

        else:
            # 预测模式：返回嵌入向量
            embeddings = self.backbone(inputs)
            data_samples['embedding'] = embeddings
            return [data_samples]
