'''
@Author       : gongzhang4
@Date         : 2025-11-13 09:29:43
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-14 10:15:44
@FilePath     : auto_cls.py
@Description  : 自动分类脚本
'''

'''
@Author       : gongzhang4
@Date         : 2025-11-12 11:25:17
@LastEditors  : error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
@LastEditTime : 2025-11-13 09:29:12
@FilePath     : auto_cls_v4.py
@Description  : ConvNeXt特征提取 + DBSCAN聚类实现图像自动分类
'''

import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, SpectralClustering
from sklearn.preprocessing import StandardScaler
import shutil
from torch import nn
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
from mmengine.model import BaseModule
from sklearn.metrics.pairwise import pairwise_distances, cosine_similarity
from sklearn.neighbors import NearestNeighbors

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
model_path = "/data/zhanggong/workspace/project/move_vsion/mmengine-template/work_dirs/type_sampler_experiment/best_overall_epoch_80.pth"
EMBEDDING_DIM = 128


class ConvNeXtFeatureExtractor(BaseModule):
    def __init__(self, pretrained=True, embedding_dim=128, freeze_base=False, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        # 加载预训练的ConvNeXt Base模型
        if pretrained:
            self.base_model = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        else:
            self.base_model = convnext_base(weights=None)

        # 获取ConvNeXt分类器输入特征数
        in_features = self.base_model.classifier[2].in_features

        # 替换分类头为全局平均池化+展平
        self.base_model.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()  # 全局平均池化  # 展平为一维向量
        )

        # 自定义嵌入层
        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
            nn.Linear(1024, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        # 冻结基础模型参数
        if pretrained and freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.base_model(x)  # 基础特征提取
        embeddings = self.embedding_head(features)  # 生成嵌入向量
        return embeddings


class ConvNeXtFeatureExtractorWarp(nn.Module):
    """ConvNeXt特征提取器包装类"""

    def __init__(self, embedding_dim=EMBEDDING_DIM, pretrained=False):
        super().__init__()
        self.backbone = ConvNeXtFeatureExtractor(embedding_dim=embedding_dim, pretrained=pretrained)

    def forward(self, x):
        return self.backbone(x)


def load_model(model_path):
    """加载训练好的模型"""
    model = ConvNeXtFeatureExtractorWarp(embedding_dim=EMBEDDING_DIM, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device)['state_dict'])
    model.to(device)
    model.eval()  # 设置为评估模式
    return model


class ROI_Dataset(Dataset):
    """ROI图像数据集"""

    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')  # 确保为RGB格式
        if self.transform:
            image = self.transform(image)
        return image, self.image_files[idx]


def extract_features(roi_dir, batch_size=32):
    """使用ConvNeXt提取图像特征"""
    # 定义图像预处理
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # 创建数据集和数据加载器
    dataset = ROI_Dataset(roi_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    if len(dataset) == 0:
        print("未找到任何ROI图像")
        return None, None

    # 加载特征提取模型
    feature_extractor = load_model(model_path)
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    # 提取特征
    features_list = []
    filenames = []
    print(f"正在使用ConvNeXt提取{len(dataset)}个ROI图像的特征...")

    with torch.no_grad():  # 不计算梯度，节省内存
        for images, names in dataloader:
            images = images.to(device)
            features = feature_extractor(images)
            features = features.view(features.size(0), -1)  # 展平特征
            features_list.append(features.cpu().numpy())
            filenames.extend(names)

    # 合并所有批次的特征
    features = np.vstack(features_list)
    print(f"特征提取完成，特征维度: {features.shape}")
    return features, filenames


def cluster_with_dbscan(features, filenames, eps=0.5, min_samples=5, roi_dir="roi_crops", output_dir="dbscan_clusters"):
    """使用DBSCAN对特征进行聚类"""
    # distance_matrix = pairwise_distances(features, metric='cosine')  # 计算特征相似度取值范围(-1,1)
    # dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
    # clusters = dbscan.fit_predict(distance_matrix)
    spectral = SpectralClustering(
        n_clusters=None, affinity='cosine', n_neighbors=10, assign_labels='kmeans', random_state=45
    )
    clusters = spectral.fit_predict(features)

    # 创建聚类结果目录
    os.makedirs(output_dir, exist_ok=True)
    for i in np.unique(clusters):
        if i == -1:  # 噪声点聚类
            cluster_dir = os.path.join(output_dir, "cluster_noise")
        else:
            cluster_dir = os.path.join(output_dir, f"cluster_{i}")
        os.makedirs(cluster_dir, exist_ok=True)

    # 复制图像到对应聚类目录
    for file, cluster_id in zip(filenames, clusters):
        src_path = os.path.join(roi_dir, file)
        if cluster_id == -1:
            dest_path = os.path.join(output_dir, "cluster_noise", file)
        else:
            dest_path = os.path.join(output_dir, f"cluster_{cluster_id}", file)
        shutil.copy2(src_path, dest_path)

    # 显示聚类统计信息
    cluster_counts = np.bincount(clusters)
    print(f"DBSCAN聚类完成！结果保存在 {output_dir} 目录下")
    for i, count in enumerate(cluster_counts):
        print(f"聚类 {i}: {count} 张图像")
    return clusters


def connective_cluster(similarity_matrix, threshold=0.95):
    """
    基于相似度矩阵的连通性聚类
    :param similarity_matrix: 相似度矩阵，形状为 (n_samples, n_samples)
    :param threshold: 相似度阈值，高于该阈值的样本被认为是相似的
    :return: 聚类标签，形状为 (n_samples,)
    """
    n_samples = similarity_matrix.shape[0]
    visited = [False] * n_samples  # 标记样本是否已访问
    label = [-1] * n_samples  # 初始化聚类标签
    current_label = 0  # 当前聚类标签
    for i in range(n_samples):
        if not visited[i]:
            queue = [i]  # 初始化队列
            visited[i] = True
            label[i] = current_label
            while queue:
                current = queue.pop(0)  # 取出队列中的第一个样本
                # 找到与当前样本相似的样本
                similar_samples = np.where(similarity_matrix[current] > threshold)[0]
                for s in similar_samples:
                    if not visited[s]:
                        queue.append(s)
                        visited[s] = True
                        label[s] = current_label
            current_label += 1  # 切换到下一个聚类
    return np.array(label)


def copy_files_to_fold(clusters, filenames, roi_dir, output_dir):
    # 创建聚类结果目录
    os.makedirs(output_dir, exist_ok=True)
    for i in np.unique(clusters):
        cluster_dir = os.path.join(output_dir, f"cluster_{i}")
        os.makedirs(cluster_dir, exist_ok=True)

    # 复制图像到对应聚类目录
    for file, cluster_id in zip(filenames, clusters):
        src_path = os.path.join(roi_dir, file)
        dest_path = os.path.join(output_dir, f"cluster_{cluster_id}", file)
        shutil.copy2(src_path, dest_path)

    # 显示聚类统计信息
    cluster_counts = np.bincount(clusters)
    print(f"DBSCAN聚类完成！结果保存在 {output_dir} 目录下")
    for i, count in enumerate(cluster_counts):
        print(f"聚类 {i}: {count} 张图像")


def visualize_clusters(roi_dir, clusters, filenames, num_samples=5):
    """可视化每个聚类的样本图像"""
    unique_clusters = np.unique(clusters)
    num_clusters = len(unique_clusters)

    plt.figure(figsize=(15, 3 * num_clusters))
    for idx, cluster_id in enumerate(unique_clusters):
        cluster_name = f"Cluster {cluster_id}" if cluster_id != -1 else "Noise Cluster"
        cluster_files = [f for f, c in zip(filenames, clusters) if c == cluster_id]
        sample_files = cluster_files[:num_samples]  # 限制样本数量

        for i, file in enumerate(sample_files):
            img_path = os.path.join(roi_dir, file)
            img = Image.open(img_path)
            plt.subplot(num_clusters, num_samples, idx * num_samples + i + 1)
            plt.imshow(img)
            plt.title(cluster_name)
            plt.axis('off')

    plt.tight_layout()
    plt.savefig(f"dbscan_cluster_visualization_{fold_name}.png")
    print(f"聚类可视化结果已保存为 dbscan_cluster_visualization_{fold_name}.png")
    plt.show()


def plot_k_distance(features, min_samples):
    """绘制K距离图，帮助确定eps"""
    # 计算每个样本的最近邻距离（用余弦距离，与聚类一致）
    nbrs = NearestNeighbors(n_neighbors=min_samples, metric='cosine').fit(features)
    distances, _ = nbrs.kneighbors(features)  # distances.shape: [n_samples, min_samples]
    # 取每个样本的第min_samples-1个最近邻距离（即第k个距离，k=min_samples）
    k_distances = distances[:, -1]
    # 排序并绘图
    k_distances_sorted = np.sort(k_distances)
    plt.figure(figsize=(10, 5))
    plt.plot(k_distances_sorted)
    plt.xlabel("样本索引（排序后）")
    plt.ylabel(f"第{min_samples}个最近邻距离")
    plt.title("K距离图（寻找拐点处的距离作为eps）")
    plt.grid(True)
    plt.show()
    return k_distances_sorted


if __name__ == "__main__":
    # 设置参数
    root_path = r"/data/zhanggong/workspace/project/move_vsion/mmengine-template/data/merged_data"
    output_path = "/data/zhanggong/workspace/data/mobile_vision/case3/merged_data_out"
    fold_names = os.listdir(root_path)
    for fold_name in fold_names:
        roi_directory = os.path.join(root_path, fold_name, "roi_crops")
        output_directory = f"{fold_name}_convnext_clusters"

        # 步骤1: 提取特征
        features, filenames = extract_features(roi_directory)
        sim_matrix = cosine_similarity(features)
        sim_matrix = (sim_matrix + 1) / 2  # 将范围从(-1,1)映射到(0,1)
        clusters = connective_cluster(sim_matrix, threshold=0.99)
        copy_files_to_fold(clusters, filenames, roi_directory, os.path.join(output_path, output_directory))
        visualize_clusters(roi_directory, clusters, filenames)
        # break

"""         if features is not None and filenames: 
            # 步骤2: DBSCAN聚类
            clusters = cluster_with_dbscan(
                features,
                filenames,
                eps=0.01,
                min_samples=5,
                roi_dir=roi_directory,
                output_dir=os.path.join(root_path, output_directory),
            )

            # 步骤3: 可视化聚类结果
            visualize_clusters(roi_directory, clusters, filenames) """
