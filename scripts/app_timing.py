"""Cost of the app settings: median time per photo of the engine (no file decoding or encoding),
with and without mirror averaging, and with background removal at 256 and 320.

    python scripts/app_timing.py --out results/app/timing.json

The configurations are interleaved (one call each per round), so that slow periods of a shared
machine affect all of them alike.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deshade.inference import DeShade  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shadow", default=os.path.join(ROOT, "weights", "app", "shadow_lite_L.onnx"))
ap.add_argument("--matte", default=os.path.join(ROOT, "weights", "app", "matte_lite_L.onnx"))
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--rounds", type=int, default=30, help="rounds for 640x480 (a third of them for 12 MP)")
args = ap.parse_args()
shadow, matte, out, threads, rounds = args.shadow, args.matte, args.out, args.threads, args.rounds
rng = np.random.default_rng(0)


def photo(h, w):
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x / w, y / h, ((x // 97 + y // 89) % 2) * 0.5 + 0.25], -1) * 255
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


photos = {"640x480": photo(480, 640), "12MP": photo(3000, 4000)}
engines = {
    "shadow, paper setting": (DeShade(shadow_model=shadow, threads=threads, workers=threads), "remove_shadow"),
    "shadow, flip": (DeShade(shadow_model=shadow, threads=threads, workers=threads, flip=True), "remove_shadow"),
    "matte 256": (DeShade(matte_model=matte, threads=threads, workers=threads), "matte"),
    "matte 320": (DeShade(matte_model=matte, threads=threads, workers=threads, matte_size=320), "matte"),
    "matte 320, flip": (DeShade(matte_model=matte, threads=threads, workers=threads, matte_size=320, flip=True),
                        "matte"),
}
res = {"shadow": os.path.relpath(shadow, ROOT), "matte": os.path.relpath(matte, ROOT), "threads": threads,
       "rounds": rounds, "cpu_count": os.cpu_count(), "processor": platform.processor() or platform.machine(),
       "median_ms": {}}
for pname, img in photos.items():
    n = rounds if pname == "640x480" else max(5, rounds // 3)
    times = {k: [] for k in engines}
    for eng, fn in engines.values():
        getattr(eng, fn)(img)  # warm-up
    for _ in range(n):
        for k, (eng, fn) in engines.items():
            t0 = time.perf_counter()
            getattr(eng, fn)(img)
            times[k].append((time.perf_counter() - t0) * 1e3)
    for k, ts in times.items():
        res["median_ms"][f"{pname} | {k}"] = float(np.median(ts))
        q1, q3 = np.percentile(ts, 25), np.percentile(ts, 75)
        print(f"{pname:8s} {k:24s} median {np.median(ts):7.1f} ms  (IQR {q1:.1f}-{q3:.1f})", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with open(out, "w") as f:
    json.dump(res, f, indent=2)
