import os
import random
import shutil
from pathlib import Path

# 设置随机种子以确保结果可重现
random.seed(42)

# 数据集根目录
data_root = Path("data/All_data")

# 划分比例（训练集占比）
train_ratio = 0.8

# 创建统一的训练集和验证集根目录
train_root = data_root.parent / "train"
val_root = data_root.parent / "val"
train_root.mkdir(exist_ok=True)
val_root.mkdir(exist_ok=True)

# 遍历每个型号文件夹
for model_folder in data_root.iterdir():
    if not model_folder.is_dir():
        continue

    model_name = model_folder.name
    print(f"处理型号: {model_name}")

    # 在训练集和验证集中创建型号目录
    train_model_dir = train_root / model_name
    val_model_dir = val_root / model_name
    train_model_dir.mkdir(exist_ok=True)
    val_model_dir.mkdir(exist_ok=True)

    # 遍历每个聚类文件夹
    for cluster_folder in model_folder.iterdir():
        if not cluster_folder.is_dir():
            continue

        cluster_name = cluster_folder.name
        print(f"  处理聚类: {cluster_name}")

        # 在训练集和验证集中创建对应的聚类目录
        train_cluster_dir = train_model_dir / cluster_name
        val_cluster_dir = val_model_dir / cluster_name
        train_cluster_dir.mkdir(exist_ok=True)
        val_cluster_dir.mkdir(exist_ok=True)

        # 获取当前聚类中的所有图像文件
        image_files = list(cluster_folder.glob("*.jpg"))

        # 打乱文件列表
        random.shuffle(image_files)

        # 计算训练集和验证集的分割点
        split_point = int(len(image_files) * train_ratio)

        # 分配文件到训练集
        for img_file in image_files[:split_point]:
            shutil.copy2(img_file, train_cluster_dir / img_file.name)

        # 分配文件到验证集
        for img_file in image_files[split_point:]:
            shutil.copy2(img_file, val_cluster_dir / img_file.name)

    print(f"  型号 {model_name} 划分完成")

print("所有型号的数据集划分完成！")
print(f"训练集比例: {train_ratio*100}%")
print(f"验证集比例: {(1-train_ratio)*100}%")
print(f"数据集结构:")
print(f"  - {train_root}/ (训练集根目录)")
print(f"    - 型号1/")
print(f"    - 型号2/")
print(f"    - ...")
print(f"  - {val_root}/ (验证集根目录)")
print(f"    - 型号1/")
print(f"    - 型号2/")
print(f"    - ...")
