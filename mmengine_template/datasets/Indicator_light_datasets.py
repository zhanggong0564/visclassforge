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
import random


@DATASETS.register_module()
class IndicatorLightDataset(BaseDataset):
    def __init__(self, data_root, ann_file, pipeline=None, test_mode=False, serialize_data=True):
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            test_mode=test_mode,
            serialize_data=serialize_data,
        )
        # print(self.data_list[0])####序列化的时候清空了data_list

    def load_data_list(self):
        data_list = []
        if os.path.exists(self.ann_file):
            with open(self.ann_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    image_path, label = line.split()
                    data_list.append(
                        dict(
                            img_path=os.path.join(self.data_root, image_path),
                            label=int(label),
                        )
                    )
            return data_list
        print(f"标注文件 {self.ann_file} 不存在，自动生成...")
        print(os.getcwd())
        for cls_name in os.listdir(self.data_root):
            cls_dir = os.path.join(self.data_root, cls_name)
            image_files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            for img_file in image_files:
                img_path = os.path.join(cls_dir, img_file)
                data_list.append(dict(img_path=img_path, label=int(cls_name), type_name=cls_name))
        random.shuffle(data_list)
        with open(self.ann_file, 'w') as f:
            for item in data_list:
                # 提取相对路径（相对于data_root）
                rel_path = os.path.relpath(item['img_path'], self.data_root)
                f.write(f"{rel_path} {item['label']}\n")

        print(f"生成标注文件: {self.ann_file}，包含 {len(data_list)} 个样本")
        return data_list

    def __getitem__(self, idxs):
        result = dict()

        data_info = self.data_list[idxs]
        # img = Image.open(data_info['img_path']).convert('RGB')
        img_path = data_info['img_path']
        label = data_info['label']
        if self.pipeline:
            data = self.pipeline(data_info)
            img = data['img'].permute(2, 0, 1)
            result['inputs'] = img

        data_samples = dict(label=label, img_path=img_path)
        result['data_samples'] = data_samples
        return result

    def __len__(self):
        return len(self.data_list)


if __name__ == '__main__':
    from mmcv import LoadImageFromFile, Resize, ToTensor, Normalize

    pipeline = [
        LoadImageFromFile(),
        Resize(scale=(224, 224)),
        Normalize(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
        ToTensor(keys=['img']),
    ]

    dataset = IndicatorLightDataset(
        data_root='/data/zhanggong/workspace/project/move_vsion/mmengine-template/data/train',
        ann_file='/data/zhanggong/workspace/project/move_vsion/mmengine-template/data/train/trainannotations.txt',
        pipeline=pipeline,
        test_mode=False,
        serialize_data=False,
    )
    print(dataset[0])
