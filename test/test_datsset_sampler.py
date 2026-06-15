import os
import argparse
import random
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from mmcv.transforms import Compose

# 导入MMCV变换
from mmcv.transforms import (
    LoadImageFromFile,
    Resize,
    RandomFlip,
    Normalize,
    ToTensor
)

# 导入自定义数据集和采样器
from mmengine_template.datasets import BalancedCategoryDataset
from mmengine_template.datasets import PerTypeBatchSampler

def parse_args():
    parser = argparse.ArgumentParser(description='验证使用MMCV的数据集和采样器')
    parser.add_argument('--data-root', default='../data', help='数据集根目录')
    parser.add_argument('--ann-file', default='test.txt', help='标注文件')
    parser.add_argument('--batch-size', default=32, type=int, help='批次大小')
    parser.add_argument('--num-samples-per-class', default=8, type=int, help='每个类别的样本数')
    parser.add_argument('--epochs-per-type', default=1, type=int, help='每个型号的训练轮次')
    parser.add_argument('--shuffle-types', action='store_true', help='是否打乱型号顺序')
    parser.add_argument('--vis-samples', default=5, type=int, help='可视化样本数量')
    return parser.parse_args()

def validate_dataset(dataset):
    """验证数据集基本信息和数据加载"""
    print("="*50)
    print("开始验证数据集...")
    
    # 1. 基本信息检查
    print(f"总样本数: {len(dataset)}")
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查数据路径")
    
    # 2. 统计型号和类别分布
    type_names = set()
    type_class_counts = {}  # {型号: {类别: 样本数}}
    type_sample_counts = {}  # {型号: 总样本数}
    
    for data_info in dataset.data_list:
        type_name = data_info['type_name']
        label = data_info['label']
        
        # 统计型号
        type_names.add(type_name)
        type_sample_counts[type_name] = type_sample_counts.get(type_name, 0) + 1
        
        # 统计类别
        if type_name not in type_class_counts:
            type_class_counts[type_name] = {}
        type_class_counts[type_name][label] = type_class_counts[type_name].get(label, 0) + 1
    
    # 打印统计结果
    print(f"型号数量: {len(type_names)}, 型号列表: {sorted(type_names)}")
    for type_name in sorted(type_names):
        print(f"  型号 {type_name}: 总样本数 {type_sample_counts[type_name]}, "
              f"类别数 {len(type_class_counts[type_name])}")
    
    # 3. 检查样本路径有效性
    check_indices = random.sample(range(len(dataset)), min(10, len(dataset)))
    for idx in check_indices:
        img_path = dataset.data_list[idx]['img_path']
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"样本路径不存在: {img_path}")
    print("样本路径检查通过")
    
    # 4. 检查数据加载和基本变换
    sample_idx = random.randint(0, len(dataset)-1)
    try:
        sample = dataset[sample_idx]
        assert 'img' in sample, "数据加载失败，未找到'img'键"
        assert 'label' in sample, "数据加载失败，未找到'label'键"
        assert 'type_name' in sample, "数据加载失败，未找到'type_name'键"
        print(f"数据加载检查通过，样本形状: {sample['img'].shape}")
    except Exception as e:
        raise RuntimeError(f"数据加载错误: {str(e)}")
    
    return type_names, type_class_counts

def validate_sampler(dataloader, type_names, num_batches=5):
    """验证采样器逻辑和批次组成"""
    print("\n" + "="*50)
    print("开始验证采样器...")
    
    # 1. 获取采样器
    sampler = dataloader.batch_sampler
    if not isinstance(sampler, PerTypeBatchSampler):
        raise TypeError(f"采样器类型错误，预期 PerTypeBatchSampler，实际 {type(sampler)}")
    
    # 2. 检查批次输出
    batch_types = []  # 记录每个批次的主要型号
    batch_class_dist = []  # 记录每个批次的类别分布
    
    for batch_idx, data in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
            
        # 获取当前批次的型号和类别
        types_in_batch = data['type_name']
        labels_in_batch = [l.item() for l in data['label']]
        
        # 检查批次大小
        assert len(types_in_batch) == sampler.batch_size, \
            f"批次大小不一致，预期 {dataloader.batch_size}，实际 {len(types_in_batch)}"
        
        # 统计当前批次的型号分布
        type_counts = {t: types_in_batch.count(t) for t in set(types_in_batch)}
        dominant_type = max(type_counts.items(), key=lambda x: x[1])[0]
        batch_types.append(dominant_type)
        
        # 统计当前批次的类别分布
        class_counts = {l: labels_in_batch.count(l) for l in set(labels_in_batch)}
        batch_class_dist.append(class_counts)
        
        print(f"\n批次 {batch_idx + 1}:")
        print(f"  型号分布: {type_counts}")
        print(f"  类别分布: {class_counts}")
        print(f"  图像形状: {data['img'].shape}")
        
        # 检查每个类别的样本数是否符合预期
        for count in class_counts.values():
            assert count == sampler.num_samples_per_class, \
                f"类别样本数不符合预期，预期 {sampler.num_samples_per_class}，实际 {count}"
    
    # 3. 检查型号切换逻辑
    print("\n型号训练顺序检查:")
    print(f"  实际批次型号序列: {batch_types}")
    print(f"  预期每个型号连续训练 {sampler.epochs_per_type} 轮")
    
    return batch_types, batch_class_dist

def visualize_mmcv_augmentations(dataset, num_samples=5):
    """可视化MMCV数据增强效果，对比原始图像和增强后图像"""
    print("\n" + "="*50)
    print(f"可视化 {num_samples} 个样本的增强效果...")
    
    # 创建一个不包含随机增强的流水线，用于获取原始图像
    original_pipeline = Compose([
        LoadImageFromFile(),
        Resize(scale=(224, 224)),
    ])
    
    # 创建画布
    plt.figure(figsize=(15, 6 * num_samples))
    
    for i in range(min(num_samples, len(dataset))):
        # 随机选择样本
        idx = random.randint(0, len(dataset)-1)
        data_info = dataset.data_list[idx]
        
        # 获取原始图像
        original_data = original_pipeline(results=data_info)
        original_img = original_data['img']  # MMCV默认返回BGR格式
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)  # 转换为RGB用于显示
        
        # 获取增强后的图像
        augmented_data = dataset[idx]
        # 如果是Tensor，转换为numpy并调整格式
        if isinstance(augmented_data['img'], torch.Tensor):
            augmented_img = augmented_data['img'].cpu().numpy()
            # augmented_img = np.transpose(augmented_img, (1, 2, 0))  # CHW -> HWC
            # 反归一化
            mean = np.array([123.675, 116.28, 103.53])  # MMCV的均值（BGR）
            std = np.array([58.395, 57.12, 57.375]) 
            augmented_img = augmented_img * std + mean
            augmented_img = cv2.cvtColor(np.array(augmented_img,np.uint8), cv2.COLOR_BGR2RGB)  # 转换为RGB
            # augmented_img = np.clip(augmented_img, 0, 1)
        else:
            augmented_img = cv2.cvtColor(augmented_data['img'], cv2.COLOR_BGR2RGB)
        
        # 绘制原始图像
        plt.subplot(num_samples, 2, 2*i + 1)
        plt.title(f"原始图像\n型号: {data_info['type_name']}, 类别: {data_info['label']}")
        plt.axis('off')
        
        # 绘制增强后图像
        plt.subplot(num_samples, 2, 2*i + 2)
        plt.title("增强后图像")
        plt.axis('off')
    
    plt.tight_layout()
    save_path = 'mmcv_augmentation_visualization.png'
    plt.savefig(save_path)
    print(f"增强效果可视化已保存至 {save_path}")
    plt.close()

def main():
    args = parse_args()
    
    # 1. 创建MMCV数据增强流水线
    train_pipeline = [
        LoadImageFromFile(),  # MMCV的图像加载器
        Resize(scale=(256, 256)),
        RandomFlip(prob=0.5, direction='horizontal'),
        RandomFlip(prob=0.2, direction='vertical'),
        Resize(scale=(224, 224)),
        Normalize(
            mean=[123.675, 116.28, 103.53],  # MMCV默认使用BGR格式的均值
            std=[58.395, 57.12, 57.375],
            to_rgb=False  # 保持BGR格式
        ),
        ToTensor(keys=['img'])
    ]
    
    # 2. 创建数据集
    dataset = BalancedCategoryDataset(
        data_root=args.data_root,
        ann_file=args.ann_file,
        pipeline=train_pipeline,
        serialize_data=False
    )
    
    # 3. 验证数据集
    type_names, type_class_counts = validate_dataset(dataset)
    
    # 4. 创建采样器
    sampler = PerTypeBatchSampler(
        dataset=dataset,
        batch_size=args.batch_size,
        num_samples_per_class=args.num_samples_per_class,
        epochs_per_type=args.epochs_per_type,
        shuffle_types=args.shuffle_types
    )
    
    # 5. 创建数据加载器
    dataloader = DataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        num_workers=2,
        collate_fn=lambda x: {
            'img': torch.stack([item['img'] for item in x]),
            'label': torch.tensor([item['label'] for item in x]),
            'type_name': [item['type_name'] for item in x],
            'img_path': [item['img_path'] for item in x]
        }
    )
    
    # 6. 验证采样器
    validate_sampler(dataloader, type_names)
    
    # 7. 可视化增强效果
    visualize_mmcv_augmentations(dataset, args.vis_samples)
    
    print("\n" + "="*50)
    print("数据集和采样器验证完成！")

if __name__ == '__main__':
    main()
