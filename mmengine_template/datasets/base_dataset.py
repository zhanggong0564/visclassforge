import os

import numpy as np
import torch
from mmengine.dataset import BaseDataset


def to_chw_tensor(image):
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image)
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)
    if image.ndim == 3 and image.shape[-1] in (1, 3, 4):
        image = image.permute(2, 0, 1)
    return image.contiguous()


class AnnotationImageDataset(BaseDataset):
    """支持自动生成文本标注的图像数据集基类。"""

    SAMPLE_FIELDS = ('label', 'img_path')

    def load_data_list(self):
        if os.path.exists(self.ann_file):
            with open(self.ann_file, encoding='utf-8') as file:
                return [
                    self.parse_ann_line(line.strip()) for line in file
                    if line.strip()
                ]

        data_list, annotation_lines = self.scan_data_root()
        os.makedirs(os.path.dirname(self.ann_file) or '.', exist_ok=True)
        with open(self.ann_file, 'w', encoding='utf-8') as file:
            file.write('\n'.join(annotation_lines))
            if annotation_lines:
                file.write('\n')
        return data_list

    def __getitem__(self, idx):
        data_info = self.data_list[idx]
        result = {}
        if self.pipeline:
            result['inputs'] = to_chw_tensor(
                self.pipeline(data_info.copy())['img'])
        result['data_samples'] = {
            key: data_info[key]
            for key in self.SAMPLE_FIELDS if key in data_info
        }
        return result

    def parse_ann_line(self, line):
        raise NotImplementedError

    def scan_data_root(self):
        raise NotImplementedError
