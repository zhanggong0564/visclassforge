'''
@Author       : gongzhang4
@Date         : 2025-11-17 09:43:24
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-21 11:35:50
@FilePath     : split_data_v2.py
@Description  :
'''

import os
import random
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# 设置随机种子以确保结果可重现
random.seed(42)

# 数据集根目录
data_root = Path("data/images")

# 划分比例（训练集占比）
train_ratio = 0.8

# 创建统一的训练集和验证集根目录
train_root = data_root.parent / "train"
val_root = data_root.parent / "val"
train_root.mkdir(exist_ok=True)
val_root.mkdir(exist_ok=True)
image_files = []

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

    image_files = list(model_folder.iterdir())
    image_files = [img for img in image_files if img.is_file() and img.suffix == ".jpg"]
    random.shuffle(image_files)
    train_files, val_files = train_test_split(image_files, train_size=train_ratio, random_state=42)
    # 分配文件到训练集
    for img_file in train_files:
        shutil.copy2(img_file, train_model_dir / img_file.name)

    # 分配文件到验证集
    for img_file in val_files:
        shutil.copy2(img_file, val_model_dir / img_file.name)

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
