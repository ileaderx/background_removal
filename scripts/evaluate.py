"""Evaluate trained models.

Shadow removal on ISTD (540 test triplets):
    python scripts/evaluate.py --task shadow --ckpt runs/shadow_lite_L/final.pt --out results/shadow_lite_L.json
    python scripts/evaluate.py --task shadow --identity --out results/shadow_identity.json   # input as output

Background removal on DUTS-TE (5,019 images):
    python scripts/evaluate.py --task matte --ckpt runs/matte_lite_L/final.pt --out results/matte_lite_L.json

Inference settings evaluated for shadow removal
    protocol : network on the 256x256 resized image, metrics at 256x256 (standard protocol)
    decoupled: network at 256 px long side (256x192), maps guided-upsampled to 640x480
    direct   : network on the full 640x480 image
    bicubic  : network at 256x256, output bicubic-upsampled to 640x480 (how the thesis app
               returned full-size images)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.data import DUTSTest, ISTDTest  # noqa: E402
from deshade.guided_filter import fast_guided_upsample_torch, rgb_to_gray_torch  # noqa: E402
from deshade.metrics import ShadowMetrics, SODMetrics, resize_protocol  # noqa: E402
from deshade.checkpoint import checkpoint_meta, load_generator  # noqa: E402
from deshade.models import relight, shadow_output  # noqa: E402


def to_t(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float() / 255.0


def to_u8(t):
    return (t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)


def net_size_for(h, w, long_side):
    s = long_side / max(h, w)
    return max(32, int(round(h * s / 32)) * 32), max(32, int(round(w * s / 32)) * 32)


@torch.no_grad()
def shadow_infer(G, a, img, mode, long_side=256, gf=(2, 1e-3)):
    """img: uint8 HxWx3. Returns uint8 output at the resolution required by mode."""
    if a is None:  # identity baseline
        return img
    if a["model"] == "pix2pix":
        torch.manual_seed(0)  # dropout is active at inference in the thesis model
        x = to_t(img if img.shape[:2] == (256, 256) else np.array(Image.fromarray(img).resize((256, 256), Image.BICUBIC)))
        out = (G(x * 2 - 1) + 1) / 2
        out = to_u8(out)
        if mode in ("protocol",):
            return out
        return np.array(Image.fromarray(out).resize((img.shape[1], img.shape[0]), Image.BICUBIC))
    x = to_t(img)
    out_mode = a["output"]
    if mode in ("protocol", "direct"):
        maps = G(x)
        return to_u8(shadow_output(x, maps, out_mode)[0])
    if mode == "bicubic":
        x256 = to_t(np.array(Image.fromarray(img).resize((256, 256), Image.BICUBIC)))
        out = to_u8(shadow_output(x256, G(x256), out_mode)[0])
        return np.array(Image.fromarray(out).resize((img.shape[1], img.shape[0]), Image.BICUBIC))
    # decoupled
    nh, nw = net_size_for(*img.shape[:2], long_side)
    x_lr = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    maps = G(x_lr)
    if out_mode == "relight":
        maps_hr = fast_guided_upsample_torch(rgb_to_gray_torch(x_lr), maps[:, :6], rgb_to_gray_torch(x), *gf)
        return to_u8(relight(x, maps_hr))
    rgb_lr = shadow_output(x_lr, maps, "rgb")[0]
    return to_u8(F.interpolate(rgb_lr, size=x.shape[-2:], mode="bilinear", align_corners=False))


@torch.no_grad()
def matte_infer(G, img, net=256, upsample="guided", gf=(2, 1e-3)):
    x = to_t(img)
    x_lr = to_t(np.array(Image.fromarray(img).resize((net, net), Image.BILINEAR)))
    a_lr = torch.sigmoid(G(x_lr))
    if upsample == "guided":
        a = fast_guided_upsample_torch(rgb_to_gray_torch(x_lr), a_lr, rgb_to_gray_torch(x), *gf).clamp(0, 1)
    else:
        a = F.interpolate(a_lr, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return (a[0, 0].numpy() * 255.0 + 0.5).astype(np.uint8)


def eval_shadow(G, a, modes, save_dir=None, save_n=0, limit=0):
    ds = ISTDTest()
    n = len(ds) if not limit else min(limit, len(ds))
    res, times = {}, {}
    for mode in modes:
        if a is not None and a["model"] == "pix2pix" and mode in ("direct", "decoupled"):
            continue
        met, t_acc = ShadowMetrics(), 0.0
        for i in range(n):
            A, B, C, name = ds[i]
            if mode == "protocol":
                inp, gt, msk = resize_protocol(A), resize_protocol(C), resize_protocol(B, is_mask=True)
            else:
                inp, gt, msk = A, C, B > 127
            t0 = time.time()
            out = shadow_infer(G, a, inp, mode)
            t_acc += time.time() - t0
            met.update(out, gt, msk)
            if save_dir and i < save_n:
                os.makedirs(f"{save_dir}/{mode}", exist_ok=True)
                Image.fromarray(out).save(f"{save_dir}/{mode}/{os.path.splitext(name)[0]}.png")
        res[mode] = met.result()
        times[mode] = t_acc / n
        print(mode, json.dumps(res[mode]), f"{times[mode]*1000:.1f} ms/img (torch, eval loop)", flush=True)
    return res, times


def eval_matte(G, upsamples, net=256, save_dir=None, save_n=0, limit=0):
    ds = DUTSTest()
    n = len(ds) if not limit else min(limit, len(ds))
    res = {}
    for up in upsamples:
        met = SODMetrics()
        for i in range(n):
            img, gt, name = ds[i]
            pred = matte_infer(G, img, net, up)
            met.update(pred, gt)
            if save_dir and i < save_n:
                os.makedirs(f"{save_dir}/{up}", exist_ok=True)
                Image.fromarray(pred).save(f"{save_dir}/{up}/{name}.png")
        res[up] = met.result()
        print(up, json.dumps(res[up]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["shadow", "matte"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--identity", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="protocol,decoupled,direct,bicubic")
    ap.add_argument("--upsample", default="guided,bilinear")
    ap.add_argument("--net", type=int, default=256)
    ap.add_argument("--save-dir")
    ap.add_argument("--save-n", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    G, a = (None, None) if args.identity else load_generator(args.ckpt)
    meta = None if args.identity else checkpoint_meta(args.ckpt)
    if args.task == "shadow":
        res, times = eval_shadow(G, a, args.modes.split(","), args.save_dir, args.save_n, args.limit)
        out = {"task": "shadow", "ckpt": args.ckpt, "identity": args.identity, "results": res,
               "eval_ms_per_img": {k: v * 1000 for k, v in times.items()}, "train_args": a, "meta": meta}
    else:
        res = eval_matte(G, args.upsample.split(","), args.net, args.save_dir, args.save_n, args.limit)
        out = {"task": "matte", "ckpt": args.ckpt, "net": args.net, "results": res, "train_args": a, "meta": meta}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
