"""Loading trained generators from ``scripts/train.py`` checkpoints (PyTorch)."""

from __future__ import annotations

import torch

from .models import Pix2PixGenerator, build_lite


def load_generator(path: str):
    """Return ``(generator in eval mode, training arguments dict)``.

    ``final.pt`` holds the EMA weights of the lightweight generator (or the raw
    weights of the pix2pix baseline); ``ckpt.pt``/``snapshot_*.pt`` hold the
    full training state, from which the EMA (or raw) generator is taken."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if a["model"] == "pix2pix":
        G = Pix2PixGenerator()
    else:
        G = build_lite(a["task"], a["size"], pretrained=False, attention=not a["no_attention"], output=a["output"])
    if "state_dict" in ck:
        sd = ck["state_dict"]
    elif ck.get("G_ema") is not None:
        sd = ck["G_ema"]
    else:
        sd = ck["G"]
    G.load_state_dict(sd)
    G.eval()
    return G, a


def checkpoint_meta(path: str) -> dict:
    """Training iterations and CPU training time (minutes) stored with a checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "train_minutes" in ck:
        return {"iters": ck.get("iters"), "train_minutes": ck["train_minutes"]}
    return {"iters": ck.get("it"), "train_minutes": ck["elapsed"] / 60 if "elapsed" in ck else None}
