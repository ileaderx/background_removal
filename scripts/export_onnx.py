"""Export a trained generator to ONNX (FP32) and, optionally, INT8.

    python scripts/export_onnx.py --ckpt runs/shadow_lite_L/final.pt --out weights/shadow_lite_L.onnx --int8
    python scripts/export_onnx.py --ckpt runs/matte_lite_L/final.pt  --out weights/matte_lite_L.onnx  --int8

The exported graph takes an RGB image in [0, 1] of any size that is a
multiple of 32 (``image``: 1x3xHxW) and returns the maps consumed by
:mod:`deshade.inference` (``maps``: 1x7xHxW log-gain, offset and shadow
probability for shadow removal; 1x1xHxW alpha for background removal).

INT8 uses ONNX Runtime static quantization (QDQ, per-channel weights) with
images from the training set for calibration. The output head is kept in
floating point because its log-gains are applied exponentially.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.checkpoint import load_generator  # noqa: E402
from deshade.data import CACHE  # noqa: E402
from deshade.inference import net_size_for  # noqa: E402
from deshade.models import ExportWrapper  # noqa: E402


def export_fp32(G, path, opset=18):
    wrapper = ExportWrapper(G).eval()
    x = torch.rand(1, 3, 256, 256)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        from torch.export import Dim

        h, w = Dim("h", min=32, max=8192), Dim("w", min=32, max=8192)
        prog = torch.onnx.export(
            wrapper,
            (x,),
            input_names=["image"],
            output_names=["maps"],
            dynamic_shapes={"x": {2: h, 3: w}},
            opset_version=opset,
            dynamo=True,
            external_data=False,
        )
        prog.optimize()
        prog.save(path, external_data=False)
        how = "dynamo"
    except Exception as e:  # older/newer exporters: fall back to TorchScript export
        print("dynamo export failed, falling back to the TorchScript exporter:", repr(e)[:300])
        torch.onnx.export(
            wrapper,
            (x,),
            path,
            input_names=["image"],
            output_names=["maps"],
            dynamic_axes={"image": {2: "h", 3: "w"}, "maps": {2: "h", 3: "w"}},
            opset_version=min(opset, 17),
            dynamo=False,
        )
        how = "torchscript"
    return how


def check(G, path, task, sizes=((256, 256), (192, 256), (480, 640), (96, 160))):
    """Largest deviation from PyTorch on random inputs of several sizes, and
    mean/max deviation on natural images (training images not used for
    calibration)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    wrapper = ExportWrapper(G).eval()
    rand = {}
    for h, w in sizes:
        x = torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(h * w))
        with torch.no_grad():
            ref = wrapper(x).numpy()
        rand[f"{h}x{w}"] = float(np.abs(sess.run(None, {name: x.numpy()})[0] - ref).max())
    diffs = []
    for img in calibration_batches(task, 8, seed=12345):
        x = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            ref = wrapper(x).numpy()
        diffs.append(np.abs(sess.run(None, {name: x.numpy()})[0] - ref))
    nat = {
        "mean_abs_diff_per_channel": [float(np.mean([d[0, c].mean() for d in diffs])) for c in range(diffs[0].shape[1])],
        "max_abs_diff": float(max(d.max() for d in diffs)),
    }
    return {"random_inputs_max_abs_diff": rand, "natural_images": nat}


def calibration_batches(task, n, seed=0, mixed_shapes=True):
    """n training images at the network resolutions used at inference
    (histogram-based calibrators need a single shape: ``mixed_shapes=False``)."""
    rng = np.random.default_rng(seed)
    if task == "shadow":
        A256 = np.load(os.path.join(CACHE, "istd_train_A256.npy"), mmap_mode="r")
        A = np.load(os.path.join(CACHE, "istd_train_A.npy"), mmap_mode="r")
        idx = rng.choice(len(A), n, replace=False)
        for k, i in enumerate(idx):
            if k % 2 == 0 or not mixed_shapes:  # standard 256x256 protocol input
                img = np.asarray(A256[i])
            else:  # decoupled inference input for a 640x480 photo (256x192)
                nh, nw = net_size_for(*A.shape[1:3], 256)
                img = np.asarray(Image.fromarray(np.asarray(A[i])).resize((nw, nh), Image.BILINEAR))
            yield img
    else:
        X = np.load(os.path.join(CACHE, "duts_train_X320.npy"), mmap_mode="r")
        idx = rng.choice(len(X), n, replace=False)
        for i in idx:
            yield np.asarray(Image.fromarray(np.asarray(X[i])).resize((256, 256), Image.BILINEAR))


def quantize_int8(fp32_path, int8_path, task, n_calib=64, method="minmax"):
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = int8_path + ".pre.onnx"
    quant_pre_process(fp32_path, pre, skip_symbolic_shape=True)
    model = onnx.load(pre)
    convs = [nd.name for nd in model.graph.node if nd.op_type == "Conv"]
    exclude = convs[-1:]  # the output head stays in floating point
    in_name = model.graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = (
                {in_name: (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()}
                for img in calibration_batches(task, n_calib, mixed_shapes=(method == "minmax"))
            )

        def get_next(self):
            return next(self.it, None)

    cm = {
        "minmax": CalibrationMethod.MinMax,
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
    }[method]
    if method == "minmax":  # moving-average min/max: robust to outliers, bounded memory
        extra = {"CalibMovingAverage": True}  # mean of per-image min/max (ReduceMin/Max: tiny memory)
    elif method == "percentile":
        extra = {"CalibPercentile": 99.999}
    else:
        extra = {}
    quantize_static(
        pre,
        int8_path,
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=cm,
        nodes_to_exclude=exclude,
        extra_options=extra,
    )
    os.remove(pre)
    for f in os.listdir(os.path.dirname(os.path.abspath(int8_path))):
        if f.startswith("augmented_model") and f.endswith(".onnx"):
            os.remove(os.path.join(os.path.dirname(os.path.abspath(int8_path)), f))
    return exclude


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="FP32 .onnx path; INT8 goes to <out>.int8.onnx")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-n", type=int, default=64)
    ap.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    G, a = load_generator(args.ckpt)
    if a["model"] != "lite":
        sys.exit("only the lightweight generator is exported (the pix2pix baseline is evaluated in PyTorch)")
    t0 = time.time()
    how = export_fp32(G, args.out, args.opset)
    info = {"ckpt": args.ckpt, "task": a["task"], "size": a["size"], "exporter": how,
            "fp32": {"file": args.out, "bytes": os.path.getsize(args.out), "vs_torch": check(G, args.out, a["task"])}}
    print(json.dumps(info["fp32"], indent=1))
    if args.int8:
        q = args.out[:-5] + ".int8.onnx" if args.out.endswith(".onnx") else args.out + ".int8.onnx"
        excluded = quantize_int8(args.out, q, a["task"], args.calib_n, args.calib_method)
        info["int8"] = {"file": q, "bytes": os.path.getsize(q), "calibration_images": args.calib_n,
                        "calibration": args.calib_method, "float_nodes": excluded,
                        "vs_torch": check(G, q, a["task"])}
        print(json.dumps(info["int8"], indent=1))
    info["seconds"] = time.time() - t0
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
