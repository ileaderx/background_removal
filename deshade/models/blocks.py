"""Building blocks for the lightweight generator."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class DSConv(nn.Module):
    """Depthwise-separable 3x3 convolution: DW conv -> BN -> ReLU -> PW conv -> BN -> ReLU.

    A k x k standard convolution with C_in -> C_out channels costs
    k^2 * C_in * C_out multiply-accumulates per pixel; the separable version
    costs k^2 * C_in + C_in * C_out, i.e. roughly 8-9x fewer for k = 3.
    ReLU (not Hardswish) keeps the block friendly to INT8 quantization.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020): a 1-D convolution
    over the globally pooled channel descriptor; adds only k parameters."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3), keepdim=True)  # B, C, 1, 1
        y = self.conv(y.squeeze(-1).transpose(1, 2))  # B, 1, C
        y = torch.sigmoid(y.transpose(1, 2).unsqueeze(-1))  # B, C, 1, 1
        return x * y


class DecoderBlock(nn.Module):
    """Bilinear x2 upsampling, skip concatenation, two DSConvs, optional ECA."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, attention: bool = True):
        super().__init__()
        self.conv1 = DSConv(in_ch + skip_ch, out_ch)
        self.conv2 = DSConv(out_ch, out_ch)
        self.att = ECA(out_ch) if attention else nn.Identity()

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.att(self.conv2(self.conv1(x)))
