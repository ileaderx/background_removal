"""Torch-free inference engine (NumPy + ONNX Runtime).

This is the code path used by the web app and the command-line tool. The
network always runs at a small resolution (about 256 px); its compact maps are
transferred to the full resolution of the photograph with the fast guided
filter, in horizontal bands so that the memory stays bounded. The network cost
is therefore the same for a thumbnail and for a 12-megapixel photograph, and
only a few cheap per-pixel operations scale with the image size.

>>> from deshade.inference import DeShade, load_image
>>> eng = DeShade("weights/shadow_lite_L.onnx", "weights/matte_lite_L.onnx")
>>> img = load_image("photo.jpg")              # uint8 (H, W, 3)
>>> res = eng.remove_shadow(img)               # res.image: uint8 (H, W, 3)
>>> alpha = eng.matte(img).alpha               # uint8 (H, W)
>>> rgba = composite(img, alpha, "transparent")
"""

from __future__ import annotations

import hashlib
import io
import os
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

from .guided_filter import GuidedUpsampler, _box_mean_np, rgb_to_gray_np

__all__ = [
    "DeShade",
    "MatteResult",
    "ShadowResult",
    "composite",
    "encode_image",
    "load_image",
    "net_size_for",
]


def net_size_for(h: int, w: int, long_side: int, multiple: int = 32):
    """Network input size: the long side scaled to ``long_side`` with both
    sides rounded to a multiple of 32 (the encoder's total stride)."""
    s = long_side / max(h, w)
    return (
        max(multiple, int(round(h * s / multiple)) * multiple),
        max(multiple, int(round(w * s / multiple)) * multiple),
    )


def load_image(src, max_pixels: int | None = None) -> np.ndarray:
    """Read an image file/bytes into uint8 RGB, honouring EXIF orientation.

    Transparent images are flattened on white. If ``max_pixels`` is given,
    larger images are downscaled (aspect ratio kept)."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    im = Image.open(src)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    if max_pixels and im.width * im.height > max_pixels:
        s = (max_pixels / (im.width * im.height)) ** 0.5
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    return np.asarray(im)


def encode_image(arr: np.ndarray, fmt: str = "png", quality: int = 95) -> bytes:
    """Encode a uint8 (H, W), (H, W, 3) or (H, W, 4) array."""
    fmt = fmt.lower()
    im = Image.fromarray(arr)
    buf = io.BytesIO()
    if fmt in ("jpg", "jpeg"):
        if im.mode == "RGBA":
            im = im.convert("RGB")
        im.save(buf, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 2)
    elif fmt == "webp":
        im.save(buf, "WEBP", quality=quality, method=4)
    else:
        im.save(buf, "PNG", compress_level=1)  # fast: the encoder dominates otherwise
    return buf.getvalue()


def _resize_u8(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Antialiased bilinear resize (PIL's filter matches PyTorch's
    ``interpolate(..., antialias=True)`` used during training)."""
    if img.shape[:2] == (h, w):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def _session(path: str, threads: int | None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


@dataclass
class ShadowResult:
    image: np.ndarray  # uint8 (H, W, 3), shadow-free
    mask: np.ndarray  # uint8 (H, W), predicted shadow probability x 255
    timings: dict = field(default_factory=dict)


@dataclass
class MatteResult:
    alpha: np.ndarray  # uint8 (H, W), foreground opacity x 255
    timings: dict = field(default_factory=dict)


def _describe_file(path: str | None) -> dict | None:
    """Name, size and the start of the SHA-256 of a model file (tells models with the same name apart)."""
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": h.hexdigest()[:16]}


class DeShade:
    """Shadow and background removal with ONNX models exported by
    ``scripts/export_onnx.py``.

    Parameters
    ----------
    shadow_model, matte_model:
        paths to the ONNX files (either may be ``None``).
    threads:
        ONNX Runtime intra-op threads (``None``/0 = library default).
    shadow_long_side:
        long side of the network input for shadow removal (256 in the paper).
    matte_size:
        square network input for background removal (256 in the paper).
    radius, eps:
        fast guided filter parameters (low-resolution radius, regulariser).
    band_rows:
        number of output rows processed at once (bounds peak memory).
    flip:
        also run the network on the mirrored image and average the two predictions
        (one more network pass at the small resolution; the full-resolution work is unchanged).
    """

    def __init__(
        self,
        shadow_model: str | None = None,
        matte_model: str | None = None,
        threads: int | None = None,
        shadow_long_side: int = 256,
        matte_size: int = 256,
        radius: int = 2,
        eps: float = 1e-3,
        band_rows: int = 128,
        workers: int | None = None,
        flip: bool = False,
    ):
        self.shadow_path, self.matte_path = shadow_model, matte_model
        self.shadow = _session(shadow_model, threads) if shadow_model else None
        self.matte_sess = _session(matte_model, threads) if matte_model else None
        self.shadow_long_side = shadow_long_side
        self.matte_size = matte_size
        self.radius, self.eps = radius, eps
        self.band_rows = band_rows
        self.flip = bool(flip)
        self._files = None  # model file descriptions, computed by info() on first use
        # Bands are independent and NumPy releases the GIL inside its kernels,
        # so large photos are post-processed by a small thread pool.
        self.workers = int(workers or threads or min(4, os.cpu_count() or 1))
        self._pool = None

    def _bands(self, H: int, W: int, fn):
        starts = range(0, H, self.band_rows)
        if self.workers <= 1 or H * W < 1_000_000:
            for s in starts:
                fn(s, min(H, s + self.band_rows))
            return
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="deshade")
        list(self._pool.map(lambda s: fn(s, min(H, s + self.band_rows)), starts))

    # ------------------------------------------------------------------
    @staticmethod
    def _run(sess, small_u8: np.ndarray) -> np.ndarray:
        x = (small_u8.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]
        name = sess.get_inputs()[0].name
        return sess.run(None, {name: np.ascontiguousarray(x)})[0][0]

    def _predict(self, sess, small_u8: np.ndarray) -> np.ndarray:
        out = self._run(sess, small_u8)
        if self.flip:  # mirror-averaged prediction
            mirrored = self._run(sess, np.ascontiguousarray(small_u8[:, ::-1]))
            out = 0.5 * (out + mirrored[..., ::-1])
        return out

    def info(self) -> dict:
        if self._files is None:
            self._files = {k: _describe_file(p) for k, p in (("shadow", self.shadow_path), ("matte", self.matte_path))}
        return {
            "shadow": self._files["shadow"],
            "matte": self._files["matte"],
            "shadow_long_side": self.shadow_long_side,
            "matte_size": self.matte_size,
            "guided_filter": {"radius": self.radius, "eps": self.eps},
            "flip": self.flip,
        }

    # ------------------------------------------------------------------
    def remove_shadow(self, img: np.ndarray) -> ShadowResult:
        """img: uint8 (H, W, 3) RGB. Returns the shadow-free image at the
        input resolution and the predicted shadow mask."""
        if self.shadow is None:
            raise RuntimeError("no shadow-removal model loaded")
        t0 = time.perf_counter()
        H, W = img.shape[:2]
        nh, nw = net_size_for(H, W, self.shadow_long_side)
        small = _resize_u8(img, nh, nw)
        t1 = time.perf_counter()
        out = self._predict(self.shadow, small)  # (7, nh, nw): log-gain(3), offset(3), mask prob(1)
        t2 = time.perf_counter()
        maps = np.ascontiguousarray(out[:6].transpose(1, 2, 0))
        same = (H, W) == (nh, nw)  # image already at network size: use the maps as they are
        if not same:
            guide_lr = rgb_to_gray_np(small.astype(np.float32) * (1.0 / 255.0))
            up = GuidedUpsampler(guide_lr, maps, H, W, self.radius, self.eps)
        result = np.empty((H, W, 3), np.uint8)

        def band(s, e):
            rows = img[s:e].astype(np.float32)
            rows *= 1.0 / 255.0
            m = maps[s:e].copy() if same else up.rows(rgb_to_gray_np(rows), s, e)
            gain = np.clip(m[..., 0:3], -3.0, 3.0)
            np.exp(gain, out=gain)
            rows *= gain
            rows += m[..., 3:6]
            np.clip(rows, 0.0, 1.0, out=rows)
            rows *= 255.0
            rows += 0.5
            result[s:e] = rows

        self._bands(H, W, band)
        mask = np.asarray(
            Image.fromarray(np.ascontiguousarray(out[6], dtype=np.float32)).resize((W, H), Image.BILINEAR)
        )
        mask = (np.clip(mask, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        t3 = time.perf_counter()
        return ShadowResult(
            result,
            mask,
            {
                "resize_ms": (t1 - t0) * 1e3,
                "network_ms": (t2 - t1) * 1e3,
                "upsample_ms": (t3 - t2) * 1e3,
                "total_ms": (t3 - t0) * 1e3,
                "net_size": [nh, nw],
                "image_size": [H, W],
            },
        )

    def matte(self, img: np.ndarray) -> MatteResult:
        """img: uint8 (H, W, 3) RGB. Returns the alpha matte at full resolution."""
        if self.matte_sess is None:
            raise RuntimeError("no background-removal model loaded")
        t0 = time.perf_counter()
        H, W = img.shape[:2]
        n = self.matte_size
        small = _resize_u8(img, n, n)
        t1 = time.perf_counter()
        a_lr = self._predict(self.matte_sess, small)  # (1, n, n) probabilities
        t2 = time.perf_counter()
        same = (H, W) == (n, n)
        if not same:
            guide_lr = rgb_to_gray_np(small.astype(np.float32) * (1.0 / 255.0))
            up = GuidedUpsampler(guide_lr, a_lr.transpose(1, 2, 0), H, W, self.radius, self.eps)
        alpha = np.empty((H, W), np.uint8)

        def band(s, e):
            if same:
                a = a_lr[0, s:e].copy()
            else:
                rows = img[s:e].astype(np.float32)
                rows *= 1.0 / 255.0
                a = up.rows(rgb_to_gray_np(rows), s, e)[..., 0]
            np.clip(a, 0.0, 1.0, out=a)
            a *= 255.0
            a += 0.5
            alpha[s:e] = a

        self._bands(H, W, band)
        t3 = time.perf_counter()
        return MatteResult(
            alpha,
            {
                "resize_ms": (t1 - t0) * 1e3,
                "network_ms": (t2 - t1) * 1e3,
                "upsample_ms": (t3 - t2) * 1e3,
                "total_ms": (t3 - t0) * 1e3,
                "net_size": [n, n],
                "image_size": [H, W],
            },
        )


# ----------------------------------------------------------------------
# Compositing
# ----------------------------------------------------------------------

def _parse_color(c) -> tuple:
    if isinstance(c, str):
        c = c.strip().lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        if len(c) != 6:
            raise ValueError("colour must be #rgb or #rrggbb")
        return tuple(int(c[i : i + 2], 16) for i in (0, 2, 4))
    return tuple(int(v) for v in c)


def _cover(bg: np.ndarray, h: int, w: int) -> np.ndarray:
    """Resize-and-centre-crop a background image so that it covers (h, w)."""
    bh, bw = bg.shape[:2]
    s = max(h / bh, w / bw)
    nh, nw = max(h, int(round(bh * s))), max(w, int(round(bw * s)))
    im = Image.fromarray(bg).resize((nw, nh), Image.BICUBIC)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return np.asarray(im)[y0 : y0 + h, x0 : x0 + w]


def _background_blur(img: np.ndarray, alpha: np.ndarray, radius: float) -> np.ndarray:
    """Blur only the background (normalised convolution, so the subject does
    not bleed into it). Done at <=1024 px and upsampled: a blurred background
    has no high frequencies, so this costs the same for any photo size."""
    H, W = alpha.shape
    s = min(1.0, 1024.0 / max(H, W))
    h, w = max(1, int(round(H * s))), max(1, int(round(W * s)))
    small = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR)).astype(np.float32)
    bgw = 1.0 - np.asarray(Image.fromarray(alpha).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255.0
    r = max(0.5, radius * s)

    def blur(a):  # three box passes ~ Gaussian with standard deviation r
        box_r = max(1, int(round((np.sqrt(4.0 * r * r + 1.0) - 1.0) / 2.0)))
        a = np.atleast_3d(a)
        for _ in range(3):
            a = _box_mean_np(a, box_r)
        return a

    num = blur(small * bgw[..., None])
    den = blur(bgw)
    bg = num / np.maximum(den, 1e-3)
    bg = np.where(den > 1e-3, bg, small)  # fully covered by the subject: keep the original
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(bg).resize((W, H), Image.BILINEAR))


def composite(
    img: np.ndarray,
    alpha: np.ndarray,
    mode: str = "transparent",
    color="#ffffff",
    background: np.ndarray | None = None,
    blur_radius: float = 16.0,
) -> np.ndarray:
    """Combine an image with its alpha matte.

    mode: ``transparent`` (RGBA), ``color`` (solid colour), ``blur``
    (background blurred, portrait style), ``image`` (replace with
    ``background``), ``black`` (the thesis' object-on-black output) or
    ``alpha`` (the matte itself)."""
    if mode == "alpha":
        return alpha
    if mode == "transparent":
        return np.dstack([img, alpha])
    a = alpha.astype(np.float32)[..., None] * (1.0 / 255.0)
    if mode == "color":
        bg = np.empty_like(img)
        bg[...] = _parse_color(color)
    elif mode == "black":
        bg = np.zeros_like(img)
    elif mode == "blur":
        bg = _background_blur(img, alpha, blur_radius)
    elif mode == "image":
        if background is None:
            raise ValueError("mode='image' needs a background image")
        bg = _cover(background, *img.shape[:2])
    else:
        raise ValueError(f"unknown mode {mode!r}")
    out = img.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    return (out + 0.5).astype(np.uint8)
