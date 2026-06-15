import os
import random

from mmengine_template.registry import DATASETS

from .base_dataset import AnnotationImageDataset


@DATASETS.register_module()
class IndicatorLightDataset(AnnotationImageDataset):
    SAMPLE_FIELDS = ('label', 'img_path')

    def parse_ann_line(self, line):
        image_path, label = line.split()
        return dict(
            img_path=os.path.join(self.data_root, image_path), label=int(label))

    def scan_data_root(self):
        data_list = []
        for class_name in sorted(os.listdir(self.data_root)):
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for image_name in sorted(os.listdir(class_dir)):
                if image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    data_list.append(
                        dict(
                            img_path=os.path.join(class_dir, image_name),
                            label=int(class_name)))
        random.shuffle(data_list)
        lines = [
            f"{os.path.relpath(item['img_path'], self.data_root)} {item['label']}"
            for item in data_list
        ]
        return data_list, lines
