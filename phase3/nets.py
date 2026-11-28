"""Phase 3 ResNet18 baselines and four-band gates."""

import torch
from torch import nn

from .inputs import REPRESENTATION_KIND, SHAPES
from .legacy import models


def gate_mlp(width):
    gate = nn.Sequential(nn.Linear(width, 16), nn.ReLU(), nn.Linear(16, 4))
    nn.init.zeros_(gate[-1].weight)
    nn.init.zeros_(gate[-1].bias)
    return gate


class Classifier(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.backbone = models.build_model(REPRESENTATION_KIND[variant])
        if variant == 'B6':
            self.gate_logits = nn.Parameter(torch.zeros(4))
        if variant in ('B7', 'M1'):
            self.gate = gate_mlp(4 if variant == 'B7' else 16)

    def gates(self, inputs, descriptor_features=None):
        if self.variant == 'B6':
            logits = self.gate_logits.expand(inputs.shape[0], -1)
        elif self.variant == 'B7':
            logits = self.gate(inputs.mean(dim=(-2, -1)))
        elif self.variant == 'M1':
            if descriptor_features is None:
                raise ValueError('M1 requires standardized raw coefficient descriptors')
            logits = self.gate(descriptor_features)
        else:
            return inputs.new_ones((inputs.shape[0], inputs.shape[1]))
        return 2 * torch.sigmoid(logits)

    def forward(self, inputs, descriptor_features=None):
        if self.variant in ('B6', 'B7', 'M1'):
            inputs = inputs * self.gates(inputs, descriptor_features)[:, :, None, None]
        return self.backbone(inputs)


def profile(model):
    """Count Conv/Linear MACs as in Phase 2, with gate scaling reported separately."""
    shape = SHAPES[REPRESENTATION_KIND[model.variant]]
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        else:
            macs += output.numel() * module.in_features

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            descriptor_features = torch.zeros((1, 16)) if model.variant == 'M1' else None
            model(torch.zeros((1, *shape)), descriptor_features)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return {
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'conv_linear_macs_per_image': macs,
        'gate_scaling_multiplications_per_image': 4 * 51 * 51 if model.variant in ('B6', 'B7', 'M1') else 0,
        'convention': 'Conv/Linear only for MACs; excludes input transforms, BN, pooling and gate activations',
    }
