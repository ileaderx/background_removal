"""Command-line shadow / background removal with the ONNX models (no PyTorch).

    python scripts/infer.py shadow photo.jpg -o photo_noshadow.png
    python scripts/infer.py background photo.jpg -o cutout.png               # transparent PNG
    python scripts/infer.py background photo.jpg -o out.jpg --mode color --color "#ffffff"
    python scripts/infer.py background photo.jpg -o out.jpg --mode blur --blur 20
    python scripts/infer.py shadow folder/ -o out_folder/                      # every image in a folder
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.inference import DeShade, composite, encode_image, load_image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["shadow", "background"])
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("-o", "--output", required=True, help="output file or folder")
    ap.add_argument("--shadow-model", default=os.path.join(ROOT, "weights", "shadow_lite_L.onnx"))
    ap.add_argument("--matte-model", default=os.path.join(ROOT, "weights", "matte_lite_L.onnx"))
    ap.add_argument("--mode", default="transparent", choices=["transparent", "alpha", "color", "blur", "image", "black"])
    ap.add_argument("--color", default="#ffffff")
    ap.add_argument("--blur", type=float, default=16.0)
    ap.add_argument("--background", help="background image for --mode image")
    ap.add_argument("--mask", help="(shadow) also save the predicted shadow mask here")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    eng = DeShade(
        shadow_model=args.shadow_model if args.task == "shadow" else None,
        matte_model=args.matte_model if args.task == "background" else None,
        threads=args.threads or None,
    )
    bg = load_image(args.background) if args.background else None

    if os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        files = sorted(f for f in os.listdir(args.input) if f.lower().endswith(EXTS))
        jobs = [(os.path.join(args.input, f), os.path.join(args.output, os.path.splitext(f)[0] + ".png")) for f in files]
    else:
        jobs = [(args.input, args.output)]

    for src, dst in jobs:
        img = load_image(src)
        fmt = os.path.splitext(dst)[1].lower().lstrip(".") or "png"
        if args.task == "shadow":
            res = eng.remove_shadow(img)
            out, timings = res.image, res.timings
            if args.mask:
                with open(args.mask, "wb") as f:
                    f.write(encode_image(res.mask, "png"))
        else:
            res = eng.matte(img)
            out, timings = composite(img, res.alpha, args.mode, args.color, bg, args.blur), res.timings
        with open(dst, "wb") as f:
            f.write(encode_image(out, fmt, args.quality))
        print(f"{src} -> {dst}", json.dumps({k: round(v, 1) for k, v in timings.items() if isinstance(v, float)}))


if __name__ == "__main__":
    main()
