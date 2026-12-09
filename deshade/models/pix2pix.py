"""Faithful PyTorch port of the pix2pix model used in the original thesis.

The original Keras code (``legacy/MINeD_Diamond.ipynb``, Sec. 2.4/3.4 of the
thesis) defines a U-Net-256 generator with 8 down-sampling stages and a
PatchGAN discriminator. Details reproduced here:

* encoder blocks: Conv 4x4/2 -> BatchNorm (always in *training* mode, i.e.
  batch statistics also at inference) -> LeakyReLU(0.2); no BN in the first
  block; bottleneck Conv 4x4/2 -> ReLU;
* decoder blocks: ConvTranspose 4x4/2 -> BatchNorm (training mode) ->
  Dropout(0.5, also active at inference) -> concat(skip) -> ReLU;
* output ConvTranspose 4x4/2 -> tanh, images scaled to [-1, 1];
* weights ~ N(0, 0.02);
* discriminator C64-C128-C256-C512-C512(s1)-C1 on the concatenated
  (source, target) pair, sigmoid/BCE, loss weight 0.5;
* generator loss = BCE_adv + lambda * L1 (lambda = 98 in the thesis text,
  100 in the notebook; the thesis value is used), Adam lr = 1e-4.

It is used as the *baseline* for accuracy and efficiency comparisons.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class _BNAlwaysTrain(nn.BatchNorm2d):
    """BatchNorm that always normalises with batch statistics (Keras
    ``BatchNormalization()(x, training=True)``)."""

    def __init__(self, c):
        super().__init__(c, track_running_stats=False)


class Pix2PixGenerator(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 3, dropout_at_inference: bool = True):
        super().__init__()
        self.dropout_at_inference = dropout_at_inference
        enc = [64, 128, 256, 512, 512, 512, 512]
        self.enc = nn.ModuleList()
        c_prev = in_ch
        for i, c in enumerate(enc):
            layers = [nn.Conv2d(c_prev, c, 4, 2, 1)]
            if i > 0:
                layers.append(_BNAlwaysTrain(c))
            layers.append(nn.LeakyReLU(0.2))
            self.enc.append(nn.Sequential(*layers))
            c_prev = c
        self.bottleneck = nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU())
        dec = [(512, 512, True), (1024, 512, True), (1024, 512, True), (1024, 512, False),
               (1024, 256, False), (512, 128, False), (256, 64, False)]
        self.dec_up = nn.ModuleList()
        self.dec_drop = []
        for cin, cout, drop in dec:
            self.dec_up.append(nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), _BNAlwaysTrain(cout)))
            self.dec_drop.append(drop)
        self.out = nn.ConvTranspose2d(128, out_ch, 4, 2, 1)
        self.apply(_init)

    def forward(self, x):
        """x in [-1, 1], spatial size divisible by 256. Returns [-1, 1]."""
        skips = []
        h = x
        for blk in self.enc:
            h = blk(h)
            skips.append(h)
        h = self.bottleneck(h)
        for up, drop, skip in zip(self.dec_up, self.dec_drop, reversed(skips)):
            h = up(h)
            if drop:
                h = nn.functional.dropout(h, 0.5, training=self.training or self.dropout_at_inference)
            h = torch.relu(torch.cat([h, skip], dim=1))
        return torch.tanh(self.out(h))


class Pix2PixDiscriminator(nn.Module):
    """Keras-faithful PatchGAN (returns logits; use BCEWithLogits)."""

    def __init__(self, in_ch: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 512, 4, 1, padding="same"), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, padding="same"),
        )
        self.apply(_init)

    def forward(self, src, tgt):
        return self.net(torch.cat([src, tgt], dim=1))
