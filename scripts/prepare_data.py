"""Decode ISTD and DUTS once into uint8 .npy caches.

Usage:
    python scripts/prepare_data.py --istd /path/to/ISTD_Dataset --duts /path/to/duts_dir

ISTD comes from the authors' release (train_A/B/C: shadow image, shadow mask,
shadow-free image; 1330 training and 540 test triplets at 640x480).
DUTS comes from the Hugging Face mirror ``nobg/DUTS`` (parquet files with
DUTS-TR = 10,553 and DUTS-TE = 5,019 image/mask pairs).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deshade.data import CACHE  # noqa: E402


def _sorted_names(folder):
    def key(n):
        a, b = os.path.splitext(n)[0].split("-")
        return int(a), int(b)

    return sorted(os.listdir(folder), key=key)


def prepare_istd(root: str, out: str):
    for split in ("train", "test"):
        names = _sorted_names(f"{root}/{split}/{split}_A")
        arrs = {k: [] for k in ("A", "B", "C", "A256", "B256", "C256")}
        for n in names:
            a = Image.open(f"{root}/{split}/{split}_A/{n}").convert("RGB")
            b = Image.open(f"{root}/{split}/{split}_B/{n}").convert("L")
            c = Image.open(f"{root}/{split}/{split}_C/{n}").convert("RGB")
            arrs["A"].append(np.array(a))
            arrs["B"].append(np.array(b))
            arrs["C"].append(np.array(c))
            if split == "train":
                arrs["A256"].append(np.array(a.resize((256, 256), Image.BICUBIC)))
                arrs["B256"].append(np.array(b.resize((256, 256), Image.BILINEAR)))
                arrs["C256"].append(np.array(c.resize((256, 256), Image.BICUBIC)))
        for k, v in arrs.items():
            if v:
                np.save(f"{out}/istd_{split}_{k}.npy", np.stack(v))
        with open(f"{out}/istd_{split}_names.json", "w") as f:
            json.dump(names, f)
        print(f"ISTD {split}: {len(names)} triplets")


def prepare_duts(duts_dir: str, out: str, size: int = 320):
    import pyarrow.parquet as pq

    tab = pq.read_table(f"{duts_dir}/duts_train.parquet")
    imgs, msks = tab.column("image").to_pylist(), tab.column("mask").to_pylist()
    n = len(imgs)
    X = np.lib.format.open_memmap(f"{out}/duts_train_X320.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    M = np.lib.format.open_memmap(f"{out}/duts_train_M320.npy", mode="w+", dtype=np.uint8, shape=(n, size, size))
    for i, (im, mk) in enumerate(zip(imgs, msks)):
        X[i] = np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB").resize((size, size), Image.BILINEAR))
        M[i] = np.array(Image.open(io.BytesIO(mk["bytes"])).convert("L").resize((size, size), Image.BILINEAR))
    X.flush()
    M.flush()
    print(f"DUTS-TR: {n} pairs cached at {size}x{size}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--istd", default="/home/user/data/istd/ISTD_Dataset")
    ap.add_argument("--duts", default="/home/user/data/duts")
    ap.add_argument("--out", default=CACHE)
    ap.add_argument("--only", choices=["istd", "duts"], default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.only in (None, "istd"):
        prepare_istd(args.istd, args.out)
    if args.only in (None, "duts"):
        prepare_duts(args.duts, args.out)
