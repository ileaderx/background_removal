"""DeShade web app: shadow and background removal in the browser.

Run locally:
    pip install -r requirements-web.txt
    uvicorn webapp.app:app --host 0.0.0.0 --port 8000

Environment variables (all optional):
    DESHADE_SHADOW_MODEL   ONNX model for shadow removal  (default weights/shadow_lite_L.onnx)
    DESHADE_MATTE_MODEL    ONNX model for background removal (default weights/matte_lite_L.onnx)
    DESHADE_THREADS        ONNX Runtime threads per request (default: library default)
    DESHADE_MAX_UPLOAD_MB  largest accepted upload in MB (default 25)
    DESHADE_MAX_PIXELS     larger images are downscaled to this many pixels (default 16000000)
    DESHADE_CONCURRENCY    requests processed at the same time (default 2)
    DESHADE_FLIP           1 = average each prediction with the one for the mirrored image (default 0)
    DESHADE_MATTE_SIZE     network input side for background removal, a multiple of 32 (default 256)

The app models in ``weights/app`` are meant to run with DESHADE_FLIP=1 and DESHADE_MATTE_SIZE=320
(README, "Models for the app").

API (multipart/form-data, field ``image``):
    POST /api/shadow       -> shadow-free image   (form: format=png|jpeg|webp, output=image|mask)
    POST /api/background   -> background removed  (form: mode=transparent|alpha|color|blur|image|black,
                                                    color=#rrggbb, blur=<px>, background=<file>, format)
    GET  /api/health       -> model information
Timings are returned in the ``X-DeShade-Timing`` header (JSON) and as ``Server-Timing``.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from deshade import __version__
from deshade.inference import DeShade, composite, encode_image, load_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SHADOW_MODEL = os.environ.get("DESHADE_SHADOW_MODEL", os.path.join(ROOT, "weights", "shadow_lite_L.onnx"))
MATTE_MODEL = os.environ.get("DESHADE_MATTE_MODEL", os.path.join(ROOT, "weights", "matte_lite_L.onnx"))
THREADS = int(os.environ.get("DESHADE_THREADS", "0")) or None
MAX_UPLOAD = int(float(os.environ.get("DESHADE_MAX_UPLOAD_MB", "25")) * 1024 * 1024)
MAX_PIXELS = int(os.environ.get("DESHADE_MAX_PIXELS", "16000000"))  # 16 MP: within every browser's canvas limit
CONCURRENCY = int(os.environ.get("DESHADE_CONCURRENCY", "2"))
FLIP = os.environ.get("DESHADE_FLIP", "0").strip().lower() not in ("", "0", "false", "no", "off")
MATTE_SIZE = int(os.environ.get("DESHADE_MATTE_SIZE", "256"))

# refuse decompression bombs early (PIL raises above 2x this value)
Image.MAX_IMAGE_PIXELS = max(MAX_PIXELS, 50_000_000)

MEDIA = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "webp": "image/webp"}
MODES = ("transparent", "alpha", "color", "blur", "image", "black")

state: dict = {"engine": None, "error": None}
_slots = threading.BoundedSemaphore(CONCURRENCY)


def _load_engine():
    shadow = SHADOW_MODEL if os.path.exists(SHADOW_MODEL) else None
    matte = MATTE_MODEL if os.path.exists(MATTE_MODEL) else None
    if not shadow and not matte:
        state["error"] = f"no ONNX model found ({SHADOW_MODEL}, {MATTE_MODEL}); see README: export_onnx.py"
        return
    state["engine"] = DeShade(shadow_model=shadow, matte_model=matte, threads=THREADS, flip=FLIP,
                              matte_size=MATTE_SIZE)


@asynccontextmanager
async def lifespan(_app):
    _load_engine()
    yield


app = FastAPI(title="DeShade", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _engine() -> DeShade:
    eng = state["engine"]
    if eng is None:
        raise HTTPException(503, state["error"] or "models not loaded")
    return eng


async def _read(upload: UploadFile | None, what: str = "image") -> bytes:
    if upload is None:
        raise HTTPException(400, f"missing file field '{what}'")
    data = bytearray()
    while chunk := await upload.read(1 << 20):
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, f"empty file '{what}'")
    return bytes(data)


def _decode(data: bytes):
    """Decode an upload; images above MAX_PIXELS are downscaled (flag returned)."""
    import io

    try:
        with Image.open(io.BytesIO(data)) as probe:  # lazy: reads the header only
            n_pixels = probe.width * probe.height
        img = load_image(data, max_pixels=MAX_PIXELS)
    except Image.DecompressionBombError:
        raise HTTPException(413, "image has too many pixels")
    except Exception:
        raise HTTPException(415, "unsupported or corrupted image file")
    return img, n_pixels > MAX_PIXELS


def _fmt(fmt: str) -> str:
    fmt = (fmt or "png").lower()
    if fmt not in MEDIA:
        raise HTTPException(400, f"format must be one of {sorted(set(MEDIA) - {'jpg'})}")
    return "jpeg" if fmt == "jpg" else fmt


def _respond(arr, fmt: str, timings: dict, downscaled: bool) -> Response:
    import time

    t0 = time.perf_counter()
    body = encode_image(arr, fmt)
    timings = dict(timings, encode_ms=(time.perf_counter() - t0) * 1e3)
    headers = {
        "X-DeShade-Timing": json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in timings.items()}),
        "Server-Timing": ", ".join(f"{k[:-3]};dur={v:.1f}" for k, v in timings.items() if k.endswith("_ms")),
        "X-DeShade-Downscaled": "1" if downscaled else "0",
        "Cache-Control": "no-store",
    }
    return Response(body, media_type=MEDIA[fmt], headers=headers)


def _guarded(fn, *args):
    with _slots:
        return fn(*args)


# ----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/health")
def health():
    eng = state["engine"]
    return JSONResponse(
        {
            "status": "ok" if eng else "no-models",
            "version": __version__,
            "models": eng.info() if eng else None,
            "error": state["error"],
            "limits": {"max_upload_mb": MAX_UPLOAD // (1024 * 1024), "max_pixels": MAX_PIXELS},
        }
    )


@app.post("/api/shadow")
async def remove_shadow(
    image: UploadFile = File(...),
    format: str = Form("png"),
    output: str = Form("image"),
):
    eng = _engine()
    if eng.shadow is None:
        raise HTTPException(503, "shadow-removal model not available")
    fmt = _fmt(format)
    if output not in ("image", "mask"):
        raise HTTPException(400, "output must be 'image' or 'mask'")
    img, downscaled = _decode(await _read(image))
    res = await run_in_threadpool(_guarded, eng.remove_shadow, img)
    arr = res.image if output == "image" else res.mask
    return await run_in_threadpool(_respond, arr, fmt if output == "image" else "png", res.timings, downscaled)


@app.post("/api/background")
async def remove_background(
    image: UploadFile = File(...),
    mode: str = Form("transparent"),
    color: str = Form("#ffffff"),
    blur: float = Form(16.0),
    format: str = Form("png"),
    background: UploadFile | None = File(None),
):
    eng = _engine()
    if eng.matte_sess is None:
        raise HTTPException(503, "background-removal model not available")
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {list(MODES)}")
    fmt = _fmt(format)
    if mode == "transparent" and fmt == "jpeg":
        raise HTTPException(400, "JPEG has no transparency: use png or webp")
    if not 0 <= blur <= 200:
        raise HTTPException(400, "blur must be between 0 and 200")
    img, downscaled = _decode(await _read(image))
    bg = None
    if mode == "image":
        bg, _ = _decode(await _read(background, "background"))

    def work():
        res = eng.matte(img)
        try:
            out = composite(img, res.alpha, mode, color=color, background=bg, blur_radius=blur)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return out, res.timings

    out, timings = await run_in_threadpool(_guarded, work)
    return await run_in_threadpool(_respond, out, fmt, timings, downscaled)
