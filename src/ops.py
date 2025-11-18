import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

def upsample(x, scale_factor=2):
    return F.interpolate(x, scale_factor=scale_factor, mode='nearest')

def downsample(x, scale_factor=2):
    return F.avg_pool2d(x, kernel_size=scale_factor)

class SNConv2d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = spectral_norm(nn.Conv2d(*args, **kwargs))
    def forward(self, x):
        return self.conv(x)

class SNLinear(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear = spectral_norm(nn.Linear(*args, **kwargs))
    def forward(self, x):
        return self.linear(x)

class ConditionalBatchNorm(nn.Module):
    def __init__(self, affine_dim, num_features):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gain = nn.Linear(affine_dim, num_features)
        self.bias = nn.Linear(affine_dim, num_features)
        self._initialize()

    def _initialize(self):
        nn.init.ones_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)

    def forward(self, x, y):
        out = self.bn(x)
        gain = self.gain(y).unsqueeze(2).unsqueeze(3)
        bias = self.bias(y).unsqueeze(2).unsqueeze(3)
        return out * gain + bias
