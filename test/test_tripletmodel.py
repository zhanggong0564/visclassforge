from mmengine_template.models import TripletRecognizer
import torch


if __name__=="__main__":
    inputs = torch.randn(6,3,224,224)
    model = TripletRecognizer(backbone_cfg={'pretrained': True},
                              loss_cfg={'margin': 0.5},
                              triplet_selector_cfg={'margin': 0.5})
    data_samples = [{'gt_label': 0}, {'gt_label': 1},{'gt_label':2},{'gt_label':0},{'gt_label':1},{'gt_label':2}]
    y = model(inputs,data_samples=data_samples,mode="loss")
    print(y.shape)