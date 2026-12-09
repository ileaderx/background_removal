"""Lightweight conditional PatchGAN discriminator with spectral normalisation."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class LitePatchDiscriminator(nn.Module):
    """Conditional PatchGAN: classifies overlapping patches of the
    (condition, output) pair as real/fake.

    Spectral normalisation (Miyato et al., ICLR 2018) replaces BatchNorm,
    which stabilises training with small batches and the least-squares GAN
    objective. With ``base=32`` the network has ~0.4 M parameters
    (vs. 2.8 M for the thesis discriminator).
    """

    def __init__(self, in_ch: int = 6, base: int = 32):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, base, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base, base * 2, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 2, base * 4, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 4, base * 4, 3, 1, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 4, 1, 3, 1, 1)),
        )

    def forward(self, cond, out):
        """cond/out in [0, 1]; mapped to [-1, 1] internally."""
        return self.net(torch.cat([cond * 2 - 1, out * 2 - 1], dim=1))
