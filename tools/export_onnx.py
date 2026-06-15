'''
@Author       : gongzhang4
@Date         : 2025-11-13 17:33:20
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-13 19:25:18
@FilePath     : export_onnx.py
@Description  : 模型导出onnx脚本
'''

import argparse
import torch
from mmengine.config import Config
from mmengine_template.registry import MODELS


class ONNXExporterWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        embeddings = self.model.backbone(inputs)
        return embeddings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='模型导出onnx脚本')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--ckpt', type=str, required=True, help='检查点路径')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    checkpoint = torch.load(args.ckpt, map_location='cpu')
    if 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    wrapper_model = ONNXExporterWrapper(model)
    wrapper_model.to(device)

    batch_size = 1
    input_shape = cfg.image_size
    input_tensor = torch.randn(batch_size, 3, *input_shape).to(device)
    print(input_tensor.shape)

    torch.onnx.export(
        wrapper_model,
        input_tensor,
        args.ckpt.replace('.pth', '.onnx'),
        opset_version=11,
        input_names=['input'],
        output_names=['embedding'],
    )
