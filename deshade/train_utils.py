"""Training helpers: EMA, LR schedule, checkpoints, exact MAC counting."""

from __future__ import annotations

import copy
import math
import os
import time

import torch
import torch.nn as nn


class EMA:
    """Exponential moving average of model weights (buffers copied)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


def lr_factor(it: int, total: int, warmup: int = 200) -> float:
    """Linear warm-up followed by cosine decay to zero."""
    if it < warmup:
        return (it + 1) / warmup
    p = (it - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def save_checkpoint(path: str, **state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


class Timer:
    def __init__(self, elapsed: float = 0.0):
        self.base = elapsed
        self.t0 = time.time()

    def elapsed(self) -> float:
        return self.base + time.time() - self.t0


@torch.no_grad()
def count_macs(model: nn.Module, *inputs) -> int:
    """Exact multiply-accumulate count of Conv/ConvTranspose/Linear layers.

    Unlike some popular profilers, transposed convolutions are counted per
    *input* element (C_in * C_out/groups * k_h * k_w * H_in * W_in), which is
    the true cost; counting per output element over-estimates a stride-2
    transposed convolution four-fold. Normalisation and activation layers are
    ignored, as is customary.
    """
    total = [0]

    def conv_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1]
        total[0] += out.numel() * (m.in_channels // m.groups) * k

    def convt_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1]
        total[0] += inp[0].numel() * (m.out_channels // m.groups) * k

    def lin_hook(m, inp, out):
        total[0] += inp[0].numel() // m.in_features * m.in_features * m.out_features

    def conv1d_hook(m, inp, out):
        total[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0]

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(convt_hook))
        elif isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv1d_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    model(*inputs)
    model.train(was_training)
    for h in hooks:
        h.remove()
    return total[0]
