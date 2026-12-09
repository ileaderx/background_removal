"""Model complexity and CPU latency benchmark.

    python scripts/benchmark.py --out results/benchmark.json --threads 1,4

Reports, for the thesis pix2pix generator and the proposed generators:
parameters, exact multiply-accumulates (MACs) at 256x256, model size, and
median single-image latency with PyTorch and ONNX Runtime; and the
end-to-end time to produce a full-resolution result (640x480 and 12 MP):

* proposed: network at 256 px long side + fast guided upsampling (DeShade engine)
* thesis pipeline: pix2pix at 256x256 + bicubic upsampling (what the thesis app did)
* direct: proposed network run on the full-resolution image (no decoupling)

Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.inference import DeShade  # noqa: E402
from deshade.models import (  # noqa: E402
    ExportWrapper,
    LitePatchDiscriminator,
    Pix2PixDiscriminator,
    Pix2PixGenerator,
    build_lite,
    count_parameters,
)
from deshade.train_utils import count_macs  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def timeit(fn, warmup=3, runs=15, min_time=0.0):
    for _ in range(warmup):
        fn()
    ts = []
    t_start = time.perf_counter()
    while len(ts) < runs or (time.perf_counter() - t_start) < min_time:
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
        if len(ts) >= 200:
            break
    return {"median_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3, "runs": len(ts)}


def ort_session(path, threads):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class _NoDropout(torch.nn.Module):
    """pix2pix generator with dropout switched off, for latency measurement
    only (same operations and cost)."""

    def __init__(self, g):
        super().__init__()
        self.g = g
        for m in self.g.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0

    def forward(self, x):
        return self.g(x)


def export_pix2pix(path):
    g = _NoDropout(Pix2PixGenerator()).eval()
    torch.onnx.export(g, (torch.rand(1, 3, 256, 256),), path, input_names=["image"], output_names=["out"],
                      opset_version=17, dynamo=False)


def complexity():
    rows = {}
    nets = {
        "pix2pix_G (thesis)": (Pix2PixGenerator(), (torch.rand(1, 3, 256, 256),)),
        "lite_L_G shadow (proposed)": (build_lite("shadow", "large", pretrained=False), (torch.rand(1, 3, 256, 256),)),
        "lite_L_G matte (proposed)": (build_lite("matte", "large", pretrained=False), (torch.rand(1, 3, 256, 256),)),
        "lite_S_G shadow": (build_lite("shadow", "small", pretrained=False), (torch.rand(1, 3, 256, 256),)),
        "pix2pix_D (thesis)": (Pix2PixDiscriminator(), (torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256))),
        "lite_D (proposed)": (LitePatchDiscriminator(), (torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256))),
    }
    for name, (m, inputs) in nets.items():
        m.eval()
        p = count_parameters(m)
        macs = count_macs(m, *inputs)
        rows[name] = {"params_M": p / 1e6, "GMACs_256": macs / 1e9, "fp32_MB": p * 4 / 2**20}
        print(f"{name:28s} params {p/1e6:7.2f} M   MACs@256 {macs/1e9:6.2f} G", flush=True)
    return rows


def torch_latency(threads):
    torch.set_num_threads(threads)
    out = {}
    x = torch.rand(1, 3, 256, 256)
    for name, g in [
        ("pix2pix_G", Pix2PixGenerator().eval()),
        ("lite_L_G", build_lite("shadow", "large", pretrained=False).eval()),
        ("lite_S_G", build_lite("shadow", "small", pretrained=False).eval()),
    ]:
        with torch.no_grad():
            out[name] = timeit(lambda: g(x))
        print(f"torch {threads}t {name}: {out[name]['median_ms']:.1f} ms", flush=True)
    return out


def ort_latency(models, threads):
    out = {}
    for name, path in models.items():
        if not path or not os.path.exists(path):
            continue
        sess = ort_session(path, threads)
        sizes = [(256, 256)] if "pix2pix" in name else [(256, 256), (192, 256)]
        for h, w in sizes:
            x = np.random.default_rng(0).random((1, 3, h, w), dtype=np.float32)
            key = f"{name}@{h}x{w}"
            out[key] = timeit(lambda: sess.run(None, {sess.get_inputs()[0].name: x}))
            print(f"ort {threads}t {key}: {out[key]['median_ms']:.1f} ms", flush=True)
    return out


def peak_memory_mb(model, h, w, threads):
    """Peak resident memory (MB) needed to produce one full-resolution result, above the loaded
    model and the decoded input image. Measured in a fresh process by sampling the resident set
    size every 2 ms while the result is computed."""
    code = f"""
import os, sys, threading, time
import numpy as np
sys.path.insert(0, {ROOT!r})
from deshade.inference import DeShade
def rss():
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
eng = DeShade(shadow_model={model!r}, threads={threads}, workers={threads})
tile = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
img = np.ascontiguousarray(np.tile(tile, ({h} // 64 + 1, {w} // 64 + 1, 1))[:{h}, :{w}])
eng.remove_shadow(img[:480, :640])
base = rss(); peak = [base]; done = threading.Event()
def sample():
    while not done.is_set():
        peak[0] = max(peak[0], rss()); time.sleep(0.002)
t = threading.Thread(target=sample); t.start()
res = eng.remove_shadow(img)
done.set(); t.join(); peak[0] = max(peak[0], rss())
print(peak[0] - base)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return float(r.stdout.strip().splitlines()[-1])


def end_to_end(models, threads, photo):
    """Time to turn a photo into a full-resolution result."""
    out = {}
    for label, (H, W) in {"640x480": (480, 640), "4000x3000 (12 MP)": (3000, 4000)}.items():
        img = np.asarray(Image.fromarray(photo).resize((W, H), Image.BICUBIC))
        row = {}
        # proposed: decoupled engine (FP32 and INT8)
        for tag in ("shadow_fp32", "shadow_int8"):
            if models.get(tag) and os.path.exists(models[tag]):
                eng = DeShade(shadow_model=models[tag], threads=threads, workers=threads)
                row[f"proposed decoupled ({tag[7:]})"] = timeit(lambda: eng.remove_shadow(img), warmup=2, runs=7)
                row[f"proposed decoupled ({tag[7:]}) breakdown"] = {
                    k: v for k, v in eng.remove_shadow(img).timings.items() if k.endswith("_ms")
                }
                row[f"proposed decoupled ({tag[7:]}) memory"] = {
                    "peak_extra_MB": peak_memory_mb(models[tag], H, W, threads)
                }
        # thesis pipeline: pix2pix at 256x256 + bicubic upsampling
        if models.get("pix2pix") and os.path.exists(models["pix2pix"]):
            sess = ort_session(models["pix2pix"], threads)

            def thesis():
                small = np.asarray(Image.fromarray(img).resize((256, 256), Image.BICUBIC), dtype=np.float32)
                x = (small / 127.5 - 1.0).transpose(2, 0, 1)[None]
                y = sess.run(None, {"image": np.ascontiguousarray(x)})[0][0]
                y = ((y.transpose(1, 2, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
                return np.asarray(Image.fromarray(y).resize((W, H), Image.BICUBIC))

            row["thesis pix2pix@256 + bicubic"] = timeit(thesis, warmup=2, runs=7)
        # direct full-resolution inference with the proposed network
        if H * W <= 1_000_000 and models.get("shadow_fp32") and os.path.exists(models["shadow_fp32"]):
            sess = ort_session(models["shadow_fp32"], threads)
            nh, nw = (H // 32) * 32, (W // 32) * 32
            x = np.random.default_rng(0).random((1, 3, nh, nw), dtype=np.float32)
            row["proposed direct full-res (network only)"] = timeit(
                lambda: sess.run(None, {"image": x}), warmup=2, runs=7
            )
        out[label] = row
        for k, v in row.items():
            if "median_ms" in v:
                print(f"e2e {threads}t {label} {k}: {v['median_ms']:.1f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/benchmark.json")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--shadow", default=os.path.join(ROOT, "weights", "shadow_lite_L.onnx"))
    ap.add_argument("--shadow-int8", default=os.path.join(ROOT, "weights", "shadow_lite_L.int8.onnx"))
    ap.add_argument("--matte", default=os.path.join(ROOT, "weights", "matte_lite_L.onnx"))
    ap.add_argument("--matte-int8", default=os.path.join(ROOT, "weights", "matte_lite_L.int8.onnx"))
    ap.add_argument("--photo", default=None, help="photo used for the end-to-end timing (default: an ISTD test image)")
    args = ap.parse_args()

    if args.photo:
        photo = np.asarray(Image.open(args.photo).convert("RGB"))
    else:
        from deshade.data import ISTDTest

        photo = ISTDTest()[0][0]

    tmp = tempfile.mkdtemp()
    p2p = os.path.join(tmp, "pix2pix.onnx")
    export_pix2pix(p2p)
    models = {
        "pix2pix": p2p,
        "shadow_fp32": args.shadow,
        "shadow_int8": args.shadow_int8,
        "matte_fp32": args.matte,
        "matte_int8": args.matte_int8,
    }
    sizes = {k: os.path.getsize(v) / 2**20 for k, v in models.items() if v and os.path.exists(v)}

    res = {
        "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                    "torch": torch.__version__, "onnxruntime": __import__("onnxruntime").__version__},
        "complexity": complexity(),
        "onnx_file_MB": sizes,
        "latency": {},
    }
    for th in [int(t) for t in args.threads.split(",")]:
        res["latency"][f"{th}_threads"] = {
            "torch_fp32_256": torch_latency(th),
            "onnxruntime": ort_latency({"pix2pix_G": p2p, "lite_L_shadow_fp32": args.shadow,
                                        "lite_L_shadow_int8": args.shadow_int8, "lite_L_matte_fp32": args.matte,
                                        "lite_L_matte_int8": args.matte_int8}, th),
            "end_to_end": end_to_end(models, th, photo),
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
