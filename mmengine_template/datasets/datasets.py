import os

from mmengine_template.registry import DATASETS

from .base_dataset import AnnotationImageDataset


@DATASETS.register_module()
class BalancedCategoryDataset(AnnotationImageDataset):
    SAMPLE_FIELDS = ('label', 'type_name', 'img_path')

    def parse_ann_line(self, line):
        type_name, image_path, label = line.split()
        return dict(
            img_path=os.path.join(self.data_root, type_name, image_path),
            label=int(label),
            type_name=type_name)

    def scan_data_root(self):
        data_list = []
        for type_name in sorted(os.listdir(self.data_root)):
            type_dir = os.path.join(self.data_root, type_name)
            if not os.path.isdir(type_dir):
                continue
            class_names = sorted(
                name for name in os.listdir(type_dir)
                if os.path.isdir(os.path.join(type_dir, name)))
            for label, class_name in enumerate(class_names):
                class_dir = os.path.join(type_dir, class_name)
                for image_name in sorted(os.listdir(class_dir)):
                    if image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        data_list.append(
                            dict(
                                img_path=os.path.join(class_dir, image_name),
                                label=label,
                                type_name=type_name))
        lines = []
        for item in data_list:
            relative_path = os.path.relpath(
                item['img_path'],
                os.path.join(self.data_root, item['type_name']))
            lines.append(
                f"{item['type_name']} {relative_path} {item['label']}")
        return data_list, lines
