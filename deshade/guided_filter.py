"""Fast guided filter (He & Sun, 2015) used for resolution-decoupled inference.

The network runs at a small, fixed resolution and predicts *smooth* maps
(relighting gains/offsets for shadow removal, an alpha matte for background
removal). The fast guided filter transfers those maps to any output
resolution while snapping their edges to the edges of the full-resolution
image. Cost is linear in the number of output pixels and independent of the
network, so a 12-megapixel photo costs the same network time as a thumbnail.

Two implementations are provided with identical maths:

* :func:`fast_guided_upsample_np` - NumPy, used by the ONNX inference engine.
* :func:`fast_guided_upsample_torch` - PyTorch, differentiable, used during
  training so the network learns maps that survive upsampling.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# NumPy implementation
# --------------------------------------------------------------------------

def _box_sum_np(x: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1)x(2r+1) window for every pixel of an (H, W, C) array,
    clipped at the borders (no padding)."""
    h, w = x.shape[:2]
    c = np.cumsum(x, axis=0, dtype=np.float64)
    out = np.empty_like(c)
    out[: r + 1] = c[r : 2 * r + 1]
    out[r + 1 : h - r] = c[2 * r + 1 :] - c[: h - 2 * r - 1]
    out[h - r :] = c[-1:] - c[h - 2 * r - 1 : h - r - 1]
    c = np.cumsum(out, axis=1)
    out2 = np.empty_like(c)
    out2[:, : r + 1] = c[:, r : 2 * r + 1]
    out2[:, r + 1 : w - r] = c[:, 2 * r + 1 :] - c[:, : w - 2 * r - 1]
    out2[:, w - r :] = c[:, -1:] - c[:, w - 2 * r - 1 : w - r - 1]
    return out2


def _box_count_1d(n: int, r: int) -> np.ndarray:
    i = np.arange(n)
    return (np.minimum(i + r, n - 1) - np.maximum(i - r, 0) + 1).astype(np.float64)


def _box_mean_np(x: np.ndarray, r: int) -> np.ndarray:
    """Mean over the (2r+1)x(2r+1) window clipped at the borders, for every
    pixel of an (H, W, C) array (float64)."""
    h, w = x.shape[:2]
    r = int(min(r, (h - 1) // 2, (w - 1) // 2))
    if r <= 0:
        return x.astype(np.float64)
    n = _box_count_1d(h, r)[:, None, None] * _box_count_1d(w, r)[None, :, None]  # separable count
    return _box_sum_np(x.astype(np.float64), r) / n


def _interp_coords(n_in: int, n_out: int):
    """Source indices and weights for 1-D linear interpolation with half-pixel
    centres (``align_corners=False`` in PyTorch)."""
    pos = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
    pos = np.clip(pos, 0, n_in - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, (pos - i0).astype(np.float32)


def _resize_bilinear_np(x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize of an (H, W, C) float array with half-pixel centres
    (matches ``torch.nn.functional.interpolate(..., align_corners=False)``)."""
    h, w = x.shape[:2]
    if (h, w) == (out_h, out_w):
        return x.astype(np.float32)
    x = x.astype(np.float32)
    x0, x1, wx = _interp_coords(w, out_w)
    y0, y1, wy = _interp_coords(h, out_h)
    wx = wx[None, :, None]
    wy = wy[:, None, None]
    hx = x[:, x0] * (1 - wx) + x[:, x1] * wx  # horizontal pass on the h input rows
    return hx[y0] * (1 - wy) + hx[y1] * wy


def guided_coefficients_np(guide_lr: np.ndarray, src_lr: np.ndarray, radius: int = 2, eps: float = 1e-3):
    """Low-resolution half of the fast guided filter.

    Fits the local linear model ``src ~= a * guide + b`` in every
    (2r+1)x(2r+1) window of the low-resolution images and returns the
    window-averaged coefficients ``(mean_a, mean_b)``, each (h, w, C) float32.
    All window means are computed in two batched box-filter passes.
    """
    if guide_lr.ndim == 2:
        guide_lr = guide_lr[..., None]
    g = guide_lr.astype(np.float64)
    p = src_lr.astype(np.float64)
    c = p.shape[2]
    m = _box_mean_np(np.concatenate([g, g * g, p, g * p], axis=2), radius)
    mean_g, mean_gg = m[..., 0:1], m[..., 1:2]
    mean_p, mean_gp = m[..., 2 : 2 + c], m[..., 2 + c :]
    a = (mean_gp - mean_g * mean_p) / (mean_gg - mean_g * mean_g + eps)
    b = mean_p - a * mean_g
    ab = _box_mean_np(np.concatenate([a, b], axis=2), radius).astype(np.float32)
    return ab[..., :c], ab[..., c:]


class GuidedUpsampler:
    """Fast guided upsampling split into a low-resolution fit and a streaming
    high-resolution application.

    The coefficients are fitted once at low resolution; :meth:`rows` then
    produces any band of output rows. Bilinear interpolation is separable, so
    the horizontal pass is done once on the few low-resolution rows and each
    output row costs only a weighted sum of two of them. Processing the output
    in bands keeps the peak memory small even for 12-megapixel photographs.
    """

    def __init__(self, guide_lr, src_lr, out_h: int, out_w: int, radius: int = 2, eps: float = 1e-3):
        mean_a, mean_b = guided_coefficients_np(guide_lr, src_lr, radius, eps)
        h, w, c = mean_a.shape
        ab = np.concatenate([mean_a, mean_b], axis=2)  # (h, w, 2C): one gather serves both
        x0, x1, wx = _interp_coords(w, out_w)
        wx = wx[None, :, None]
        hab = ab[:, x0] * (1 - wx) + ab[:, x1] * wx  # horizontal pass on the h rows
        self.hab = np.ascontiguousarray(hab, dtype=np.float32)
        self.dhab = np.ascontiguousarray(hab[np.minimum(np.arange(h) + 1, h - 1)] - hab, dtype=np.float32)
        self.y0, _, self.wy = _interp_coords(h, out_h)
        self.c = c
        self.shape = (out_h, out_w, c)

    def rows(self, guide_rows: np.ndarray, start: int, stop: int) -> np.ndarray:
        """Filtered output for rows ``start:stop``; ``guide_rows`` is the
        matching (stop-start, W) band of the high-resolution guide."""
        y0 = self.y0[start:stop]
        t = self.dhab[y0]
        t *= self.wy[start:stop, None, None]
        t += self.hab[y0]  # vertical linear interpolation: lower + w * (upper - lower)
        if guide_rows.ndim == 2:
            guide_rows = guide_rows[..., None]
        out = t[..., : self.c] * guide_rows
        out += t[..., self.c :]
        return out


def fast_guided_upsample_np(
    guide_lr: np.ndarray,
    src_lr: np.ndarray,
    guide_hr: np.ndarray,
    radius: int = 2,
    eps: float = 1e-3,
) -> np.ndarray:
    """Upsample ``src_lr`` (h, w, C) to the size of ``guide_hr`` (H, W).

    ``guide_lr``/``guide_hr`` are single-channel float images in [0, 1]
    (shape (h, w) or (h, w, 1)). Returns float32 (H, W, C).
    """
    if guide_hr.ndim == 3:
        guide_hr = guide_hr[..., 0]
    big_h, big_w = guide_hr.shape[:2]
    up = GuidedUpsampler(guide_lr, src_lr, big_h, big_w, radius, eps)
    return up.rows(guide_hr.astype(np.float32), 0, big_h)


def rgb_to_gray_np(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) float in [0, 1] -> (H, W) luminance (Rec. 601)."""
    return (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).astype(np.float32)


# --------------------------------------------------------------------------
# PyTorch implementation (imported lazily so NumPy-only users do not need it)
# --------------------------------------------------------------------------

def fast_guided_upsample_torch(guide_lr, src_lr, guide_hr, radius: int = 2, eps: float = 1e-3):
    """Differentiable fast guided upsampling.

    guide_lr: (B, 1, h, w); src_lr: (B, C, h, w); guide_hr: (B, 1, H, W).
    Returns (B, C, H, W).
    """
    import torch.nn.functional as F

    h, w = guide_lr.shape[-2:]
    r = int(min(radius, (h - 1) // 2, (w - 1) // 2))

    def box(x):
        if r <= 0:
            return x
        return F.avg_pool2d(x, kernel_size=2 * r + 1, stride=1, padding=r, count_include_pad=False)

    mean_g = box(guide_lr)
    mean_p = box(src_lr)
    cov_gp = box(guide_lr * src_lr) - mean_g * mean_p
    var_g = box(guide_lr * guide_lr) - mean_g * mean_g
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = box(a)
    mean_b = box(b)
    size = guide_hr.shape[-2:]
    a_hr = F.interpolate(mean_a, size=size, mode="bilinear", align_corners=False)
    b_hr = F.interpolate(mean_b, size=size, mode="bilinear", align_corners=False)
    return a_hr * guide_hr + b_hr


def rgb_to_gray_torch(x):
    """(B, 3, H, W) -> (B, 1, H, W) luminance."""
    return x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
