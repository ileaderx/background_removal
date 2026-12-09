"""Loss functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def lsgan_d(d_real, d_fake):
    """Least-squares GAN discriminator loss (Mao et al., ICCV 2017)."""
    return 0.5 * (((d_real.float() - 1) ** 2).mean() + (d_fake.float() ** 2).mean())


def lsgan_g(d_fake):
    return ((d_fake.float() - 1) ** 2).mean()


def l1(a, b):
    return (a - b).abs().mean()


def masked_l1(a, b, mask, eps=1.0):
    """Mean absolute error restricted to ``mask`` (soft, (B,1,H,W))."""
    w = mask.expand_as(a)
    return ((a - b).abs() * w).sum() / (w.sum() + eps)


def soft_iou_loss(prob, target, eps=1.0):
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = (prob + target - prob * target).sum(dim=(1, 2, 3))
    return (1 - (inter + eps) / (union + eps)).mean()


def bce_prob(prob, target):
    return F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), target)
