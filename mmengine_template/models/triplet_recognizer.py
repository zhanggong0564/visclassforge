import torch
from mmengine.model import BaseModel
from mmengine.runner.checkpoint import load_checkpoint
from .backbones import ConvNeXtFeatureExtractor
from .losses import TripletLoss
from .task_modules import SemiHardTripletSelector, HardTripletSelector
from mmengine_template.registry import MODELS


@MODELS.register_module()
class TripletRecognizer(BaseModel):
    """三元组识别模型，整合骨干网络、三元组选择器和损失函数"""

    def __init__(self, backbone_cfg, loss_cfg, triplet_selector_cfg, init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        # 初始化组件
        self.backbone = ConvNeXtFeatureExtractor(**backbone_cfg)
        self.loss_fn = TripletLoss(**loss_cfg)
        self.triplet_selector = SemiHardTripletSelector(**triplet_selector_cfg)
        self.triplet_selector_hard = HardTripletSelector(**triplet_selector_cfg)

    def forward(self, inputs, data_samples, mode='loss'):
        """
        前向传播

        参数:
            inputs: 输入图像张量，形状 [B, C, H, W]
            data_samples: 包含标签等信息的数据样本
            mode: 模式，'loss' 或 'predict'
        """
        if inputs.dim() > 4:
            inputs = inputs.squeeze(0)
        if mode == 'loss':
            # 训练模式：计算损失
            embeddings = self.backbone(inputs)
            labels = torch.tensor(data_samples['label'], device=inputs.device)

            # 选择半难三元组
            triplets = self.triplet_selector(embeddings, labels)

            if len(triplets) < 3:
                # 如果没有三元组，返回零损失
                print('No triplets found')
                triplets = self.triplet_selector_hard(embeddings, labels)
                if len(triplets) == 0:
                    # 如果没有三元组，返回零损失
                    print('No hard triplets found')
                    return {'loss': torch.tensor(0.0, device=inputs.device, requires_grad=True)}

            # 提取三元组嵌入
            anchor_emb = torch.stack([embeddings[i] for i, _, _ in triplets])
            positive_emb = torch.stack([embeddings[j] for _, j, _ in triplets])
            negative_emb = torch.stack([embeddings[k] for _, _, k in triplets])

            # 计算损失
            loss = self.loss_fn(anchor_emb, positive_emb, negative_emb)
            return {'loss': loss}

        else:
            # 预测模式：返回嵌入向量
            embeddings = self.backbone(inputs)
            data_samples['embedding'] = embeddings
            return [data_samples]
