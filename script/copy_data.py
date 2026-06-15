'''
@Author       : gongzhang4
@Date         : 2025-11-14 09:49:17
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-14 09:54:01
@FilePath     : copy_data.py
@Description  :
'''

import os
import shutil
import glob

# 源目录和目标目录
source_dir = '/data/zhanggong/workspace/project/move_vsion/mmengine-template/data/AllData'
dest_dir = '/data/zhanggong/workspace/project/move_vsion/mmengine-template/data/merged_data'

# 确保目标目录存在
os.makedirs(dest_dir, exist_ok=True)

# 遍历所有文件
file_count = 0
for root, dirs, files in os.walk(source_dir):
    for file in files:
        # 构建原始文件路径
        source_path = os.path.join(root, file)

        # 创建唯一的目标文件名，通过将路径分隔符替换为下划线
        # 获取相对路径
        rel_path = os.path.relpath(root, source_dir)
        # 替换路径分隔符为下划线
        if "resnet18_clusters" in rel_path:
            unique_name = rel_path.replace("_resnet18_clusters/", '_') + '_' + file
        else:
            unique_name = rel_path.replace("_convnext_clusters/", '_') + '_' + file
        # 构建目标文件路径
        dest_path = os.path.join(dest_dir, unique_name)

        # 复制文件
        shutil.copy2(source_path, dest_path)
        file_count += 1

        # 每复制100个文件显示进度
        if file_count % 100 == 0:
            print(f'已复制 {file_count} 个文件...')

print(f'复制完成！总共复制了 {file_count} 个文件到 {dest_dir}')
