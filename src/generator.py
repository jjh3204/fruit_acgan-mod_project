import torch
import torch.nn as nn
from resblock import GResBlock
from ops import SNLinear, SNConv2d

class Generator(nn.Module):
    def __init__(self, z_dim=128, class_num=3):
        super().__init__()
        self.z_dim = z_dim
        self.class_num = class_num
        self.affine_dim = z_dim + class_num  # CIFAR ACGAN-Mod 방식

        self.linear0 = SNLinear(z_dim + class_num, 4*4*512)

        # Blocks: 4x4 -> 8 -> 16 -> 32 -> 64 -> 128
        self.blocks = nn.ModuleList([
            GResBlock(512, 512, self.affine_dim),  # 4 -> 8
            GResBlock(512, 256, self.affine_dim),  # 8 -> 16
            GResBlock(256, 128, self.affine_dim),  # 16 -> 32 (pretrained max)
            GResBlock(128, 64, self.affine_dim),   # 32 -> 64 (new)
            GResBlock(64, 32, self.affine_dim)     # 64 -> 128 (new)
        ])
        self.bn4 = nn.BatchNorm2d(32)
        self.conv2d5 = SNConv2d(32, 3, 3, padding=1)
        self.activation = nn.ReLU(inplace=False)
        self.tanh = nn.Tanh()

    def forward(self, z, labels):
        # one-hot + z concat
        y = torch.cat([z, labels], 1)
        h = self.linear0(y)
        h = h.view(-1, 512, 4, 4)

        for block in self.blocks:
            h = block(h, y)

        h = self.bn4(h)
        h = self.activation(h)
        h = self.conv2d5(h)
        return self.tanh(h)

    def load_pretrained(self, pretrained_state_dict):
        own_state = self.state_dict()
        for name, param in pretrained_state_dict.items():
            if name.startswith('blocks.3') or name.startswith('blocks.4') or name.startswith('bn4') or name.startswith('conv2d5'):
                # 64, 128 block은 skip
                continue
            if name in own_state and own_state[name].shape == param.shape:
                own_state[name].copy_(param)
        print("Generator pretrained weights loaded with safe skip for 64,128 blocks.")
