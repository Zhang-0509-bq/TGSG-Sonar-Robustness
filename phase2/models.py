import torch
from torch import nn
from torchvision.models import resnet18

def build_model(kind):
    model=resnet18(weights=None,num_classes=5)
    model.conv1=nn.Conv2d(1 if kind in ('gray','gray51') else 4,64,7,stride=2,padding=3,bias=False)
    nn.init.kaiming_normal_(model.conv1.weight,mode='fan_out',nonlinearity='relu')
    return model

def profile(model,shape):
    total=[0]
    hooks=[]
    def count(module,inputs,output):
        if isinstance(module,nn.Conv2d):
            total[0]+=output.numel()*(module.in_channels//module.groups)*module.kernel_size[0]*module.kernel_size[1]
        else: total[0]+=output.numel()*module.in_features
    for module in model.modules():
        if isinstance(module,(nn.Conv2d,nn.Linear)): hooks.append(module.register_forward_hook(count))
    model.eval()
    with torch.no_grad(): model(torch.zeros((1,)+tuple(shape)))
    for hook in hooks: hook.remove()
    return {'parameters':sum(p.numel() for p in model.parameters()),'conv_linear_macs_per_image':total[0],
            'convention':'Conv/linear multiply-accumulate only; FLOPs about 2*MACs, excludes DWT/BN/pooling'}
