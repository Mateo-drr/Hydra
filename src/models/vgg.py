"""
VGG in PyTorch.

Karen Simonyan, Andrew Zisserman
Very Deep Convolutional Networks for Large-Scale Image Recognition.
https://arxiv.org/abs/1409.1556v6

Adapted for CIFAR-100 (32x32 inputs) from:
https://github.com/weiaicunzai/pytorch-cifar100/blob/master/models/vgg.py
"""

import torch.nn as nn

from src.models.model import Conv2dEinsum, HydraConv2d, Snake

cfg = {
    'vgg11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'vgg19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


def _make_layers(hydra: bool, arch: str, batch_norm: bool = True, input_size: int = 32) -> nn.Sequential:
    layers = []
    in_channels = 3
    h, w = input_size, input_size
    for v in cfg[arch]:
        if v == 'M':
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            h, w = h // 2, w // 2
        else:
            layers.append(ConvBlock(hydra, in_channels, v, batch_norm, input_size=(h, w)))
            in_channels = v
    return nn.Sequential(*layers)


class ConvBlock(nn.Module):
    def __init__(self, hydra: bool, in_channels: int, out_channels: int, batch_norm: bool, input_size=None):
        super().__init__()

        if hydra:
            conv = HydraConv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                input_size=input_size,
                stride=1,
                padding=1,
                bias=True,
            )
            # activation = nn.Identity()
            activation = Snake(out_channels)
        else:
            conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
            activation = nn.ReLU()
            # activation = Snake(out_channels)

        self.block = nn.Sequential(
            conv,
            *([nn.BatchNorm2d(out_channels)] if batch_norm else []),
            activation,
        )

    def forward(self, x):
        return self.block(x)


class VGG(nn.Module):
    def __init__(
            self, arch: str, num_classes: int = 100, batch_norm: bool = True, hydra: bool = False
    ):
        super().__init__()
        

        self.features = _make_layers(hydra, arch, batch_norm)
        # after 5x MaxPool on 32x32 input: 32/2^5 = 1x1 spatial, 512 channels
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        xf = self.features(x)
        x = xf.view(xf.size(0), -1)
        x = self.classifier(x)
        return x, xf


def vgg11_bn(num_classes: int = 100) -> VGG:
    return VGG('vgg11', num_classes)

def vgg13_bn(num_classes: int = 100) -> VGG:
    return VGG('vgg13', num_classes)

def vgg16_bn(num_classes: int = 100) -> VGG:
    return VGG('vgg16', num_classes)

def vgg19_bn(num_classes: int = 100) -> VGG:
    return VGG('vgg19', num_classes)