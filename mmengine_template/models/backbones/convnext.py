from torchvision.models import ConvNeXt_Small_Weights, convnext_small, convnext_base, ConvNeXt_Base_Weights
import torch.nn as nn
from mmengine.model import BaseModule


class ConvNeXtModel(BaseModule):
    def __init__(self, pretrained=True, num_classes=1):
        super().__init__()
        if pretrained:
            self.backbone = convnext_small(weights=ConvNeXt_Small_Weights.DEFAULT)
        else:
            self.backbone = convnext_small(weights=None)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        logits = self.backbone(x)
        return logits


class ConvNeXtFeatureExtractor(BaseModule):
    def __init__(self, pretrained=True, embedding_dim=128, freeze_base=False, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        # 加载预训练的ConvNeXt Small模型
        if pretrained:
            # self.base_model = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)
            self.base_model = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        else:
            self.base_model = convnext_small(weights=None)

        # 正确获取ConvNeXt的特征输出维度
        # ConvNeXt的分类器结构是: AdaptiveAvgPool2d + Flatten + Linear
        # 获取Linear层的输入特征数
        in_features = self.base_model.classifier[2].in_features

        # 移除原分类头，替换为全局平均池化 + 展平
        self.base_model.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()  # 全局平均池化  # 展平为一维向量
        )

        # 自定义嵌入层 - 确保输入维度与特征维度匹配
        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, 1024),  # 现在输入维度正确匹配
            nn.GELU(),  # 使用GELU激活函数
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
            nn.Linear(1024, embedding_dim),
            nn.LayerNorm(embedding_dim),  # 最终归一化
        )

        # 冻结部分底层参数
        if pretrained and freeze_base:
            # 冻结前5个阶段的参数，只微调后2个阶段和嵌入头
            # for param in list(self.base_model.features.parameters())[:-10]:
            #     param.requires_grad = False
            for param in self.base_model.parameters():
                param.requires_grad = False

    def forward(self, x):
        # 提取基础特征
        features = self.base_model(x)  # 输出形状: [batch_size, in_features]
        # 生成嵌入向量
        embeddings = self.embedding_head(features)
        return embeddings


if __name__ == "__main__":
    import torch

    inputs = torch.randn(2, 3, 224, 224)
    model = ConvNeXtModel()
    y = model(inputs)
    print(y.shape)
