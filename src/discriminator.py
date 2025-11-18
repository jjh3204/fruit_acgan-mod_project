import torch
import torch.nn as nn
from resblock import DResBlock
from ops import SNLinear

class Discriminator(nn.Module):
    def __init__(self, class_num=3):
        super().__init__()
        self.class_num = class_num

        # Blocks: 128 -> 64 -> 32 -> 16 -> 8 -> 4
        self.blocks = nn.ModuleList([
            DResBlock(3, 32, downsample=True),     # 128 -> 64 (new)
            DResBlock(32, 64, downsample=True),    # 64 -> 32 (new)
            DResBlock(64, 128, downsample=True),   # 32 -> 16 (pretrained max input)
            DResBlock(128, 256, downsample=True),  # 16 -> 8
            DResBlock(256, 512, downsample=False)  # 8 -> 4 (no downsample)
        ])

        self.linear1 = SNLinear(512*8*8, 1)      # real/fake
        self.linear2 = SNLinear(512*8*8, class_num)  # AC head

    def forward(self, x):
        h = x
        for block in self.blocks:
            h = block(h)
        h = nn.ReLU(inplace=True)(h)
        h = h.view(h.size(0), -1)
        real_fake = self.linear1(h)
        class_logits = self.linear2(h)
        return real_fake, class_logits

    def load_pretrained(self, pretrained_state_dict):
        own_state = self.state_dict()
        for name, param in pretrained_state_dict.items():
            if name.startswith('blocks.0') or name.startswith('blocks.1'):
                # 128, 64 blocks는 skip (새로 만든 것)
                continue
            if name in own_state and own_state[name].shape == param.shape:
                own_state[name].copy_(param)
        print("Discriminator pretrained weights loaded with safe skip for 128,64 blocks.")
