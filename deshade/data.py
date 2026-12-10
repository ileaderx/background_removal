"""Datasets for ISTD (shadow removal) and DUTS (background removal).

Images are pre-decoded once into uint8 ``.npy`` caches by
``scripts/prepare_data.py`` and memory-mapped at training time, so the data
pipeline costs almost nothing on a CPU-only machine. Augmentation happens on
whole batches in PyTorch.

Two sampling modes are used by the trainer:

* mode ``"A"`` (protocol resolution): the full image resized to the network
  resolution (256x256), with mild random-resized-crop jitter and flips;
* mode ``"B"`` (decoupled resolution): a high-resolution crop is used as the
  target while the network sees a 2x down-scaled copy; its maps are
  transferred back with the fast guided filter. This teaches the network to
  predict maps that survive resolution-decoupled inference.

:func:`phone_augment` adds the changes that photos uploaded to the app bring
(exposure, colour cast, sensor noise, JPEG compression).
"""

from __future__ import annotations

import io
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA_ROOT = os.environ.get("DESHADE_DATA", "/home/user/data")
CACHE = os.path.join(DATA_ROOT, "cache")


def _to_tensor(a: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W,C) or (N,H,W) -> float (N,C,H,W) in [0,1]."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.ndim == 3:
        t = t.unsqueeze(-1)
    return t.permute(0, 3, 1, 2).float().div_(255.0)


def _flip(*ts, p=0.5, gen=None):
    n = ts[0].shape[0]
    m = torch.rand(n, generator=gen) < p
    out = []
    for t in ts:
        t = t.clone()
        t[m] = t[m].flip(-1)
        out.append(t)
    return out


def _random_resized_crop(ts, out_hw, scale=(0.8, 1.0), gen=None):
    """Same random crop box for every tensor of a sample, resized to out_hw."""
    n, _, h, w = ts[0].shape
    outs = [[] for _ in ts]
    for i in range(n):
        s = float(torch.empty(1).uniform_(*scale, generator=gen))
        ch, cw = max(8, int(round(h * s))), max(8, int(round(w * s)))
        y0 = int(torch.randint(0, h - ch + 1, (1,), generator=gen))
        x0 = int(torch.randint(0, w - cw + 1, (1,), generator=gen))
        for k, t in enumerate(ts):
            crop = t[i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw]
            outs[k].append(F.interpolate(crop, size=out_hw, mode="bilinear", align_corners=False, antialias=True))
    return [torch.cat(o, 0) for o in outs]


def _jpeg(t: torch.Tensor, quality: int) -> torch.Tensor:
    a = (t.permute(1, 2, 0).numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=quality)
    b = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return torch.from_numpy(b.copy()).permute(2, 0, 1).float().div_(255.0)


def phone_augment(batch: dict, task: str, gen: torch.Generator) -> dict:
    """Changes that phone photos bring, on a batch from ``ISTDTrain``/``DUTSTrain``.

    * camera changes (half of the samples): exposure x0.7-1.3 and a colour cast of up to
      10 % per channel. They change the scene, so for shadow removal the shadow-free
      target changes in the same way;
    * sensor noise (30 %): Gaussian, standard deviation up to 6 grey levels, input only;
    * JPEG compression (30 %): quality 50-95, input only.
    """
    x = batch["x"]
    n = x.shape[0]
    pick = (torch.rand(n, 1, 1, 1, generator=gen) < 0.5).float()
    exposure = torch.empty(n, 1, 1, 1).uniform_(0.7, 1.3, generator=gen)
    cast = torch.empty(n, 3, 1, 1).uniform_(0.9, 1.1, generator=gen)
    g = 1.0 + pick * (exposure * cast - 1.0)
    x = (x * g).clamp_(0.0, 1.0)
    if task == "shadow":
        batch["y"] = (batch["y"] * g).clamp_(0.0, 1.0)
    noisy = (torch.rand(n, 1, 1, 1, generator=gen) < 0.3).float()
    sigma = torch.empty(n, 1, 1, 1).uniform_(0.0, 6.0 / 255.0, generator=gen) * noisy
    x = (x + sigma * torch.randn(x.shape, generator=gen)).clamp_(0.0, 1.0)
    for i in range(n):
        if float(torch.rand(1, generator=gen)) < 0.3:
            x[i] = _jpeg(x[i], int(torch.randint(50, 96, (1,), generator=gen)))
    batch["x"] = x
    return batch


def _random_crop(ts, out_hw, gen=None):
    n, _, h, w = ts[0].shape
    ch, cw = out_hw
    outs = [[] for _ in ts]
    for i in range(n):
        y0 = int(torch.randint(0, h - ch + 1, (1,), generator=gen))
        x0 = int(torch.randint(0, w - cw + 1, (1,), generator=gen))
        for k, t in enumerate(ts):
            outs[k].append(t[i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
    return [torch.cat(o, 0) for o in outs]


# --------------------------------------------------------------------------
# ISTD
# --------------------------------------------------------------------------

class ISTDTrain:
    """Batches of (shadow image, shadow mask, shadow-free image) in [0,1]."""

    def __init__(self, cache=CACHE, net_size=256, hr_crop=(384, 512), seed=0):
        self.A = np.load(f"{cache}/istd_train_A.npy", mmap_mode="r")
        self.B = np.load(f"{cache}/istd_train_B.npy", mmap_mode="r")
        self.C = np.load(f"{cache}/istd_train_C.npy", mmap_mode="r")
        self.A256 = np.load(f"{cache}/istd_train_A256.npy")
        self.B256 = np.load(f"{cache}/istd_train_B256.npy")
        self.C256 = np.load(f"{cache}/istd_train_C256.npy")
        self.n = len(self.A256)
        self.net_size = net_size
        self.hr_crop = hr_crop
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.n

    def _idx(self, bs):
        return np.sort(torch.randint(0, self.n, (bs,), generator=self.gen).numpy())

    def batch(self, bs: int, mode: str = "A"):
        idx = self._idx(bs)
        if mode == "A":
            a, b, c = _to_tensor(self.A256[idx]), _to_tensor(self.B256[idx]), _to_tensor(self.C256[idx])
            a, b, c = _flip(a, b, c, gen=self.gen)
            a, b, c = _random_resized_crop([a, b, c], (self.net_size, self.net_size), gen=self.gen)
            return {"x": a, "mask": b, "y": c}
        a, b, c = _to_tensor(self.A[idx]), _to_tensor(self.B[idx]), _to_tensor(self.C[idx])
        a, b, c = _flip(a, b, c, gen=self.gen)
        a, b, c = _random_crop([a, b, c], self.hr_crop, gen=self.gen)
        return {"x": a, "mask": b, "y": c}


class ISTDTest:
    """Full-resolution test triplets (uint8, HxWxC)."""

    def __init__(self, cache=CACHE):
        self.A = np.load(f"{cache}/istd_test_A.npy", mmap_mode="r")
        self.B = np.load(f"{cache}/istd_test_B.npy", mmap_mode="r")
        self.C = np.load(f"{cache}/istd_test_C.npy", mmap_mode="r")
        with open(f"{cache}/istd_test_names.json") as f:
            self.names = json.load(f)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return np.asarray(self.A[i]), np.asarray(self.B[i]), np.asarray(self.C[i]), self.names[i]


# --------------------------------------------------------------------------
# DUTS
# --------------------------------------------------------------------------

class DUTSTrain:
    """Batches of (image, saliency mask) from DUTS-TR resized to 320x320."""

    def __init__(self, cache=CACHE, net_size=256, crop=288, seed=0):
        self.X = np.load(f"{cache}/duts_train_X320.npy", mmap_mode="r")
        self.M = np.load(f"{cache}/duts_train_M320.npy", mmap_mode="r")
        self.n = len(self.X)
        self.net_size = net_size
        self.crop = crop
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.n

    def batch(self, bs: int, mode: str = "A"):
        idx = np.sort(torch.randint(0, self.n, (bs,), generator=self.gen).numpy())
        x, m = _to_tensor(self.X[idx]), _to_tensor(self.M[idx])
        x, m = _flip(x, m, gen=self.gen)
        x, m = _random_crop([x, m], (self.crop, self.crop), gen=self.gen)
        if mode == "A":
            x = F.interpolate(x, size=(self.net_size,) * 2, mode="bilinear", align_corners=False, antialias=True)
            m = F.interpolate(m, size=(self.net_size,) * 2, mode="bilinear", align_corners=False, antialias=True)
        return {"x": x, "mask": m}


class DUTSTest:
    """DUTS-TE at original resolution, decoded lazily from the parquet file."""

    def __init__(self, parquet=os.path.join(DATA_ROOT, "duts", "duts_test.parquet")):
        import pyarrow.parquet as pq

        tab = pq.read_table(parquet)
        self.images = tab.column("image").to_pylist()
        self.masks = tab.column("mask").to_pylist()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = np.array(Image.open(io.BytesIO(self.images[i]["bytes"])).convert("RGB"))
        msk = np.array(Image.open(io.BytesIO(self.masks[i]["bytes"])).convert("L"))
        name = os.path.splitext(os.path.basename(self.images[i]["path"] or f"{i}.png"))[0]
        return img, msk, name
