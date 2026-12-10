"""MedDINOv3Head: registered name for comparison experiments; backbone is ResUNet.

Network structure follows ``resunet_decoder.ResUNet`` (no external pretrained download).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import HEADS
from .decode_head import BaseDecodeHead


class ResidualConv(nn.Module):
    def __init__(self, input_dim, output_dim, stride, padding):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, output_dim, 3, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
        )
        self.conv_skip = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 3, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(output_dim),
        )

    def forward(self, x):
        return self.conv_block(x) + self.conv_skip(x)


class Upsample(nn.Module):
    def __init__(self, input_dim, output_dim, kernel, stride):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            input_dim, output_dim, kernel_size=kernel, stride=stride)

    def forward(self, x):
        return self.upsample(x)


class MedDINOv3Net(nn.Module):
    """ResUNet encoder-decoder."""

    def __init__(self, in_channels=3, filters=(32, 64, 128, 256), mid_channels=64):
        super().__init__()
        f0, f1, f2, f3 = filters
        self.input_layer = nn.Sequential(
            nn.Conv2d(in_channels, f0, 3, padding=1, bias=False),
            nn.BatchNorm2d(f0),
            nn.ReLU(inplace=True),
            nn.Conv2d(f0, f0, 3, padding=1, bias=False),
        )
        self.input_skip = nn.Conv2d(in_channels, f0, 3, padding=1, bias=False)

        self.residual_conv_1 = ResidualConv(f0, f1, 2, 1)
        self.residual_conv_2 = ResidualConv(f1, f2, 2, 1)
        self.bridge = ResidualConv(f2, f3, 2, 1)

        self.upsample_1 = Upsample(f3, f3, 2, 2)
        self.up_residual_conv1 = ResidualConv(f3 + f2, f2, 1, 1)

        self.upsample_2 = Upsample(f2, f2, 2, 2)
        self.up_residual_conv2 = ResidualConv(f2 + f1, f1, 1, 1)

        self.upsample_3 = Upsample(f1, f1, 2, 2)
        self.up_residual_conv3 = ResidualConv(f1 + f0, f0, 1, 1)

        self.output_layer = nn.Conv2d(f0, mid_channels, 1, 1, bias=False)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x1 = self.input_layer(x) + self.input_skip(x)
        x2 = self.residual_conv_1(x1)
        x3 = self.residual_conv_2(x2)
        x4 = self.bridge(x3)

        x4 = self.upsample_1(x4)
        x6 = self.up_residual_conv1(torch.cat([x4, x3], dim=1))

        x6 = self.upsample_2(x6)
        x8 = self.up_residual_conv2(torch.cat([x6, x2], dim=1))

        x8 = self.upsample_3(x8)
        x10 = self.up_residual_conv3(torch.cat([x8, x1], dim=1))

        return self.output_layer(x10)


@HEADS.register_module()
class MedDINOv3Head(BaseDecodeHead):
    """Comparison head (MedDINOv3 name); implementation is ResUNet."""

    def __init__(self,
                 in_channels=3,
                 filters=(32, 64, 128, 256),
                 mid_channels=64,
                 **kwargs):
        super().__init__(**kwargs)
        self.net = MedDINOv3Net(
            in_channels=in_channels,
            filters=tuple(filters),
            mid_channels=mid_channels)

    def forward(self, inputs):
        out = self.net(inputs)
        out = self.cls_seg(out)
        if out.shape[2:] != inputs.shape[2:]:
            out = F.interpolate(
                out, size=inputs.shape[2:], mode='bilinear', align_corners=False)
        return out
