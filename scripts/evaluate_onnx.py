"""Evaluate the deployed ONNX pipeline (exactly what the web app runs).

    python scripts/evaluate_onnx.py --task shadow --onnx weights/shadow_lite_L.onnx --out results/onnx_shadow_fp32.json
    python scripts/evaluate_onnx.py --task matte  --onnx weights/matte_lite_L.onnx  --out results/onnx_matte_fp32.json

Shadow removal is scored at the 256x256 protocol and at the full ISTD
resolution (640x480, resolution-decoupled); background removal on DUTS-TE
with the matte guided-upsampled to the original image size.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.data import DUTSTest, ISTDTest  # noqa: E402
from deshade.inference import DeShade  # noqa: E402
from deshade.metrics import ShadowMetrics, SODMetrics, resize_protocol  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["shadow", "matte"], required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    res, ms = {}, {}
    if args.task == "shadow":
        eng = DeShade(shadow_model=args.onnx, threads=args.threads or None)
        ds = ISTDTest()
        n = min(args.limit or len(ds), len(ds))
        for mode in ("protocol", "fullres"):
            met, t = ShadowMetrics(), 0.0
            for i in range(n):
                A, B, C, _ = ds[i]
                if mode == "protocol":
                    A, C, B = resize_protocol(A), resize_protocol(C), resize_protocol(B, is_mask=True)
                else:
                    B = B > 127
                t0 = time.perf_counter()
                out = eng.remove_shadow(A).image
                t += time.perf_counter() - t0
                met.update(out, C, B)
            res[mode], ms[mode] = met.result(), t / n * 1e3
            print(mode, json.dumps(res[mode]), f"{ms[mode]:.1f} ms/img", flush=True)
    else:
        eng = DeShade(matte_model=args.onnx, threads=args.threads or None)
        ds = DUTSTest()
        n = min(args.limit or len(ds), len(ds))
        met, t = SODMetrics(), 0.0
        for i in range(n):
            img, gt, _ = ds[i]
            t0 = time.perf_counter()
            alpha = eng.matte(img).alpha
            t += time.perf_counter() - t0
            met.update(alpha, gt)
        res["guided"], ms["guided"] = met.result(), t / n * 1e3
        print(json.dumps(res["guided"]), f"{ms['guided']:.1f} ms/img", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"task": args.task, "onnx": args.onnx, "bytes": os.path.getsize(args.onnx), "n": n,
                   "results": res, "ms_per_img": ms}, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
