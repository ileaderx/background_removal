"""Paired, image-by-image comparison of two shadow-removal models on the ISTD test set.

    python scripts/paired_test.py --a runs/shadow_pix2pix/final.pt --b runs/shadow_lite_L/final.pt \
        --out results/paired_shadow.json

For each of the 540 test images the Lab error in the shadow region (S), in the non-shadow region
(NS) and in the whole image (All), the PSNR and the SSIM of both models are kept, and a two-sided
Wilcoxon signed-rank test compares the two models image by image. Two settings are compared: the
256x256 protocol, and the original resolution, where model A (the thesis pix2pix) is upsampled
bicubically and model B uses the decoupled pipeline (see scripts/evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deshade.checkpoint import load_generator  # noqa: E402
from deshade.data import ISTDTest  # noqa: E402
from deshade.metrics import ShadowMetrics, resize_protocol  # noqa: E402
from evaluate import shadow_infer  # noqa: E402

KEYS = ("S", "NS", "All")
SETTINGS = {"protocol": ("protocol", "protocol"), "fullres": ("bicubic", "decoupled")}


def per_image(G, a, mode, n):
    """Per-image errors of one model in one inference mode (same order of images for every model)."""
    ds = ISTDTest()
    met = ShadowMetrics()
    for i in range(n):
        A, B, C, _ = ds[i]
        if mode == "protocol":
            inp, gt, msk = resize_protocol(A), resize_protocol(C), resize_protocol(B, is_mask=True)
        else:
            inp, gt, msk = A, C, B > 127
        met.update(shadow_infer(G, a, inp, mode), gt, msk)
    out = {k: [float(v) for v in met.pi[k]] for k in KEYS}
    out["PSNR"] = [float(v) for v in met.psnr]
    out["SSIM"] = [float(v) for v in met.ssim]
    out["summary"] = met.result()
    return out


def compare(values_a, values_b, lower_is_better):
    a, b = np.asarray(values_a), np.asarray(values_b)
    better = b < a if lower_is_better else b > a
    test = wilcoxon(a, b, alternative="two-sided")
    return {"n": int(a.size), "b_better": int(better.sum()), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "median_b_minus_a": float(np.median(b - a)), "wilcoxon_p": float(test.pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="checkpoint of model A (the thesis pix2pix)")
    ap.add_argument("--b", required=True, help="checkpoint of model B (the proposed model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    n = len(ISTDTest()) if not args.limit else args.limit
    Ga, aa = load_generator(args.a)
    Gb, ab = load_generator(args.b)
    out = {"a": args.a, "b": args.b, "n": n, "settings": {}}
    for name, (mode_a, mode_b) in SETTINGS.items():
        ra, rb = per_image(Ga, aa, mode_a, n), per_image(Gb, ab, mode_b, n)
        tests = {k: compare(ra[k], rb[k], True) for k in KEYS}
        tests["PSNR"] = compare(ra["PSNR"], rb["PSNR"], False)
        tests["SSIM"] = compare(ra["SSIM"], rb["SSIM"], False)
        out["settings"][name] = {
            "modes": {"a": mode_a, "b": mode_b},
            "summary_a": ra["summary"], "summary_b": rb["summary"], "tests": tests,
            "per_image_a": {k: [round(v, 4) for v in ra[k]] for k in (*KEYS, "PSNR", "SSIM")},
            "per_image_b": {k: [round(v, 4) for v in rb[k]] for k in (*KEYS, "PSNR", "SSIM")},
        }
        print(name, json.dumps(tests), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print("saved", args.out)


if __name__ == "__main__":
    main()
