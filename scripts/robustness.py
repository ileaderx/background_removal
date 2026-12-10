"""Accuracy on pictures that look like app uploads.

The deployed ONNX pipeline (``deshade.inference``, exactly what the web app runs) is scored on
the test sets as they are and after changes that phone photos bring:

    jpeg     JPEG compression at quality 70 (input only)
    noise    Gaussian noise, standard deviation 6 grey levels (input only)
    darker   exposure x0.75 \\  camera changes: for shadow removal the shadow-free target
    brighter exposure x1.25  } changes in the same way, since it shows the same scene
    warm     colour cast (red x1.10, blue x0.90) /

Shadow removal: the 540 ISTD test images at full resolution (640x480), Lab error as in
``evaluate.py``. Background removal: every 5th DUTS-TE image (1,004 images) at full size
(``--stride`` changes the share). ``--flip`` and ``--net-size`` set the inference options of the
app; ``--conditions clean`` scores the unchanged images only.

    python scripts/robustness.py --task shadow --onnx weights/shadow_lite_L.onnx \\
        --out results/app/robust_shadow_paper.json
    python scripts/robustness.py --task shadow --onnx weights/app/shadow_lite_L.onnx --flip \\
        --out results/app/robust_shadow_phone_flip.json
    python scripts/robustness.py --task matte --onnx weights/app/matte_lite_L.onnx --flip --net-size 320 \\
        --out results/app/robust_matte_sched_320_flip.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.data import DUTSTest, ISTDTest  # noqa: E402
from deshade.inference import DeShade  # noqa: E402
from deshade.metrics import ShadowMetrics, SODMetrics  # noqa: E402

CAMERA = {"darker": (0.75, 0.75, 0.75), "brighter": (1.25, 1.25, 1.25), "warm": (1.10, 1.0, 0.90)}
CONDITIONS = ("clean", "jpeg", "noise", "darker", "brighter", "warm")


def gains(img: np.ndarray, g) -> np.ndarray:
    return np.clip(img.astype(np.float32) * np.asarray(g, np.float32) + 0.5, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int = 70) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0.0, sigma, img.shape) + 0.5, 0, 255).astype(np.uint8)


def perturb(cond: str, img: np.ndarray, target, seed: int):
    """Returns (input, target): target is changed only by camera changes, and only if given."""
    if cond == "clean":
        return img, target
    if cond == "jpeg":
        return jpeg(img), target
    if cond == "noise":
        return noise(img, 6.0, seed), target
    g = CAMERA[cond]
    return gains(img, g), (gains(target, g) if target is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["shadow", "matte"], required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", action="store_true", help="mirror-averaged prediction")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--stride", type=int, default=0,
                    help="every n-th test image (default: all 540 ISTD images, every 5th DUTS-TE image)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--net-size", type=int, default=256,
                    help="network input: long side for shadow removal, square side for background removal")
    args = ap.parse_args()
    conds = args.conditions.split(",")
    stride = args.stride or (1 if args.task == "shadow" else 5)

    t0 = time.time()
    res = {}
    if args.task == "shadow":
        eng = DeShade(shadow_model=args.onnx, threads=args.threads or None, flip=args.flip,
                      shadow_long_side=args.net_size)
        ds = ISTDTest()
        mets = {c: ShadowMetrics() for c in conds}
        for i in range(0, len(ds), stride):
            A, B, C, _ = ds[i]
            for c in conds:
                inp, gt = perturb(c, A, C, seed=i)
                mets[c].update(eng.remove_shadow(inp).image, gt, B > 127)
        for c in conds:
            r = mets[c].result()
            res[c] = {"S": r["RMSE_S_PI"], "NS": r["RMSE_NS_PI"], "All": r["RMSE_All_PI"],
                      "PSNR": r["PSNR"], "SSIM": r["SSIM"], "n": r["n"]}
        keys = ("All", "S", "PSNR")
    else:
        eng = DeShade(matte_model=args.onnx, threads=args.threads or None, flip=args.flip,
                      matte_size=args.net_size)
        ds = DUTSTest()
        idx = range(0, len(ds), stride)
        mets = {c: SODMetrics() for c in conds}
        for i in idx:
            img, gt, _ = ds[i]
            for c in conds:
                inp, _ = perturb(c, img, None, seed=i)
                mets[c].update(eng.matte(inp).alpha, gt)
        for c in conds:
            r = mets[c].result()
            res[c] = {k: r[k] for k in ("MAE", "maxF", "wF", "Sm", "n")}
        keys = ("MAE", "maxF", "wF")
    changed = [c for c in conds if c != "clean"]
    if changed:
        res["changed_mean"] = {k: float(np.mean([res[c][k] for c in changed])) for k in keys}
    for c, r in res.items():
        print(f"{c:13s}", " ".join(f"{k}={v:.4f}" for k, v in r.items() if k != "n"), flush=True)
    out = {"task": args.task, "onnx": args.onnx, "flip": args.flip, "stride": stride, "net_size": args.net_size,
           "conditions": conds,
           "results": res, "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
