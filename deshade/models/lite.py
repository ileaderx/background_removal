"""Lightweight generator used by DeShade (proposed model).

Encoder: ImageNet-pretrained MobileNetV3 (Large or Small) truncated before the
classifier. Decoder: a U-Net style path built from depthwise-separable
convolutions with ECA channel attention, plus a full-resolution stem so fine
detail is available at the output scale.

Instead of hallucinating every output pixel (as the pix2pix generator of the
original thesis does), the generator predicts *compact, physically
meaningful maps* that are applied to the input image:

* ``task="shadow"``: a per-pixel, per-channel log-gain ``g`` and offset ``o``
  (an affine relighting model, cf. Le & Samaras, ICCV 2019) plus an auxiliary
  shadow-mask logit. Output = clip(I * exp(g) + o). Non-shadow pixels are kept
  by construction (g ~= 0, o ~= 0) and texture comes from the input itself.
* ``task="matte"``: a single alpha-matte logit. Output = alpha * I (the same
  "object on black" composite the thesis model generated pixel by pixel).

Because the maps are smooth they can be predicted at low resolution and
transferred to any resolution with the fast guided filter
(:mod:`deshade.guided_filter`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

from .blocks import DecoderBlock

# (feature indices to tap, their channels) for strides 2, 4, 8, 16, 32
_BACKBONES = {
    "mobilenet_v3_large": ([1, 3, 6, 12, 15], [16, 24, 40, 112, 160]),
    "mobilenet_v3_small": ([0, 1, 3, 8, 11], [16, 16, 24, 48, 96]),
}

SHADOW_OUT = 7  # log-gain (3) + offset (3) + mask logit (1)
MATTE_OUT = 1  # alpha logit

_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


def _build_backbone(name: str, pretrained: bool) -> nn.Sequential:
    if name == "mobilenet_v3_large":
        weights = tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        net = tvm.mobilenet_v3_large(weights=weights)
    elif name == "mobilenet_v3_small":
        weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.mobilenet_v3_small(weights=weights)
    else:
        raise ValueError(f"unknown backbone {name}")
    last = _BACKBONES[name][0][-1]
    return net.features[: last + 1]


class LiteGenerator(nn.Module):
    def __init__(
        self,
        task: str = "shadow",
        backbone: str = "mobilenet_v3_large",
        pretrained: bool = True,
        dec_channels=(96, 64, 48, 32, 24),
        stem_channels: int = 16,
        attention: bool = True,
        output: str = "relight",
    ):
        """``output`` (shadow task only): ``"relight"`` (proposed affine
        relighting maps) or ``"rgb"`` (ablation: direct RGB prediction like
        pix2pix, kept for the ablation study)."""
        super().__init__()
        if task not in ("shadow", "matte"):
            raise ValueError(task)
        self.task = task
        self.output = output if task == "shadow" else "matte"
        self.backbone_name = backbone
        self.taps, enc_ch = _BACKBONES[backbone]
        self.encoder = _build_backbone(backbone, pretrained)
        self.register_buffer("mean", torch.tensor(_IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_IMNET_STD).view(1, 3, 1, 1), persistent=False)

        # full-resolution stem (stride 1) to recover fine detail
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )
        c16, c8, c4, c2, c1 = dec_channels
        self.dec16 = DecoderBlock(enc_ch[4], enc_ch[3], c16, attention)
        self.dec8 = DecoderBlock(c16, enc_ch[2], c8, attention)
        self.dec4 = DecoderBlock(c8, enc_ch[1], c4, attention)
        self.dec2 = DecoderBlock(c4, enc_ch[0], c2, attention)
        self.dec1 = DecoderBlock(c2, stem_channels, c1, attention=False)

        if task == "shadow":
            out_ch = SHADOW_OUT if output == "relight" else 4  # rgb(3)+mask(1)
        else:
            out_ch = MATTE_OUT
        self.head = nn.Conv2d(c1, out_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ------------------------------------------------------------------
    def encode(self, x):
        feats = []
        h = (x - self.mean) / self.std
        tap_set = set(self.taps)
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i in tap_set:
                feats.append(h)
        return feats  # strides 2, 4, 8, 16, 32

    def forward(self, x):
        """x: (B, 3, H, W) RGB in [0, 1]. Returns raw maps at input resolution."""
        f2, f4, f8, f16, f32 = self.encode(x)
        d = self.dec16(f32, f16)
        d = self.dec8(d, f8)
        d = self.dec4(d, f4)
        d = self.dec2(d, f2)
        d = self.dec1(d, self.stem(x))
        return self.head(d)


# ----------------------------------------------------------------------
# Applying the predicted maps
# ----------------------------------------------------------------------

def relight(x, maps):
    """Apply shadow-removal maps. x: (B,3,H,W) in [0,1]; maps: (B,>=6,H,W)."""
    log_gain = maps[:, 0:3].clamp(-3.0, 3.0)
    offset = maps[:, 3:6]
    return (x * torch.exp(log_gain) + offset).clamp(0.0, 1.0)


def shadow_output(x, maps, output="relight"):
    """Return (shadow-free image, shadow-mask logit) at the resolution of x."""
    if output == "relight":
        return relight(x, maps), maps[:, 6:7]
    # ablation: direct RGB prediction (residual-free, like pix2pix)
    return torch.sigmoid(maps[:, 0:3]), maps[:, 3:4]


def matte_composite(x, alpha):
    """Foreground on black, i.e. the composite the thesis pix2pix generated."""
    return x * alpha


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ExportWrapper(nn.Module):
    """Wraps a generator for ONNX export: input RGB [0,1] at the network
    resolution -> raw maps. Post-processing (guided upsampling, relighting,
    compositing) is done in NumPy by :mod:`deshade.inference`."""

    def __init__(self, gen: LiteGenerator):
        super().__init__()
        self.gen = gen

    def forward(self, x):
        out = self.gen(x)
        if self.gen.task == "matte":
            return torch.sigmoid(out)
        return torch.cat([out[:, 0:6], torch.sigmoid(out[:, 6:7])], dim=1)


def build_lite(task: str, size: str = "large", pretrained: bool = True, **kw) -> LiteGenerator:
    backbone = {"large": "mobilenet_v3_large", "small": "mobilenet_v3_small"}[size]
    if size == "small":
        kw.setdefault("dec_channels", (64, 48, 32, 24, 16))
        kw.setdefault("stem_channels", 12)
    return LiteGenerator(task=task, backbone=backbone, pretrained=pretrained, **kw)


def resize(x, size, antialias=True):
    """Downscale helper used for low-resolution inference."""
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=antialias)
