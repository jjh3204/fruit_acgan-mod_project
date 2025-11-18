import torch
import torch.nn as nn
from ops import SNConv2d, ConditionalBatchNorm, upsample, downsample

class GResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, affine_dim):
        super().__init__()
        self.cbn1 = ConditionalBatchNorm(affine_dim, in_channels)
        self.cbn2 = ConditionalBatchNorm(affine_dim, out_channels)
        self.conv1 = SNConv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = SNConv2d(out_channels, out_channels, 3, padding=1)
        self.upsample = upsample

        self.learnable_sc = (in_channels != out_channels)
        if self.learnable_sc:
            self.conv_sc = SNConv2d(in_channels, out_channels, 1, padding=0)

    def forward(self, x, y):
        h = self.cbn1(x, y)
        h = nn.ReLU(inplace=True)(h)
        h = self.upsample(h)
        h = self.conv1(h)
        h = self.cbn2(h, y)
        h = nn.ReLU(inplace=True)(h)
        h = self.conv2(h)

        if self.learnable_sc:
            x = self.upsample(x)
            x = self.conv_sc(x)
        else:
            x = self.upsample(x)

        return h + x

class DResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True):
        super().__init__()
        self.conv1 = SNConv2d(in_channels, in_channels, 3, padding=1)
        self.conv2 = SNConv2d(in_channels, out_channels, 3, padding=1)
        self.downsample = downsample
        self.learnable_sc = (in_channels != out_channels)
        if self.learnable_sc:
            self.conv_sc = SNConv2d(in_channels, out_channels, 1, padding=0)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, x):
        h = self.activation(x)
        h = self.conv1(h)
        h = self.activation(h)
        h = self.conv2(h)
        if self.downsample:
            h = downsample(h)

        if self.learnable_sc:
            x = self.conv_sc(x)
            if self.downsample:
                x = downsample(x)
        elif self.downsample:
            x = downsample(x)

        return h + x
