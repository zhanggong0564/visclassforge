"""This module is used to implement and register the custom datasets.

If OpenMMLab series repositries have supported the target dataset, for example,
CocoDataset. You can simply use it by setting ``type=mmdet.CocoDataset`` in the
config file.

If you want to do some small modifications to the existing dataset,
you can inherit from it and override its methods:

Examples:
    >>> from mmdet.datasets import CocoDataset as MMDetCocoDataset
    >>>
    >>> class CocoDataset(MMDetCocoDataset):
    >>>     def load_data_list(self):
    >>>         ...

Don't worry about the duplicated name of the custom ``CocoDataset`` and the
mmdet ``CocoDataset``, they are registered into different registry nodes.

The default implementation only does the register process. Users need to rename
the ``CustomDataset`` to the real name of the target dataset, for example,
``WiderFaceDataset``, and then implement it.
"""

from mmengine.dataset import BaseDataset, Compose

from mmengine_template.registry import DATASETS
import os
import numpy as np
from PIL import Image
import torch


@DATASETS.register_module()
class BalancedCategoryDataset(BaseDataset):
    def __init__(self, data_root, ann_file, num_samples_per_class=2, pipeline=None, test_mode=False,serialize_data=True):
        super().__init__(data_root=data_root, ann_file=ann_file, pipeline=pipeline, test_mode=test_mode,serialize_data = serialize_data)
        # print(self.data_list[0])####序列化的时候清空了data_list

    def load_data_list(self):
        data_list = []
        if os.path.exists(self.ann_file):
            with open(self.ann_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    type_name, image_path, label = line.split()
                    data_list.append(
                        dict(
                            img_path=os.path.join(self.data_root, type_name, image_path),
                            label=int(label),
                            type_name=type_name,
                        )
                    )
            return data_list
        print(f"标注文件 {self.ann_file} 不存在，自动生成...")
        print(os.getcwd())
        for type_name in os.listdir(self.data_root):
            type_dir = os.path.join(self.data_root, type_name)
            if not os.path.isdir(type_dir):
                continue
            class_names = [d for d in os.listdir(type_dir) if os.path.isdir(os.path.join(type_dir, d))]
            class_id_map = {cls_name: idx for idx, cls_name in enumerate(class_names)}
            for cls_name, cls_id in class_id_map.items():
                cls_dir = os.path.join(type_dir, cls_name)
                image_files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                for img_file in image_files:
                    img_path = os.path.join(cls_dir, img_file)
                    data_list.append(dict(img_path=img_path, label=cls_id, type_name=type_name))
        with open(self.ann_file, 'w') as f:
            for item in data_list:
                # 提取相对路径（相对于data_root）
                rel_path = os.path.relpath(item['img_path'], os.path.join(self.data_root, item['type_name']))
                f.write(f"{item['type_name']} {rel_path} {item['label']}\n")

        print(f"生成标注文件: {self.ann_file}，包含 {len(data_list)} 个样本")
        return data_list

    def __getitem__(self, idxs):
        result = dict()
        imgs =[]
        labels =[]
        type_names =[]
        img_paths =[]
        for idx in idxs:
            data_info = self.data_list[idx]
        # img = Image.open(data_info['img_path']).convert('RGB')
            img_paths.append(data_info['img_path'])
            labels.append(data_info['label'])
            type_names.append(data_info['type_name'])
            if self.pipeline:
                data = self.pipeline(data_info)
                img= data['img']
                # 转换通道HWC->CHW
                img = img.transpose(2, 0, 1)
                img= torch.from_numpy(img)
                imgs.append(img)
        inputs = torch.stack(imgs)
        data_samples = dict(label=labels, type_name=type_names, img_path=img_paths)
        result['inputs'] = inputs
        result['data_samples'] = data_samples
        return result
    def __len__(self):
        return len(self.data_list)
