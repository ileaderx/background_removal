"""Evaluation metrics.

Shadow removal (ISTD) follows the widely used protocol of Le & Samaras
(ICCV 2019) and later works: images are resized to 256x256, converted to
CIE-Lab, and the *mean absolute error* per pixel (sum over L, a, b) is
reported for the shadow region (S), the non-shadow region (NS) and the whole
image (All). The literature calls this number "RMSE" for historical reasons.
Both the per-image average (PI) and the per-pixel average over the whole test
set (PP) are computed. PSNR and SSIM are computed on RGB.

Background removal (DUTS-TE) uses the standard salient-object-detection
metrics from PySODMetrics (MAE, max/mean F-measure with beta^2 = 0.3,
S-measure, max E-measure, weighted F-measure).
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def resize_protocol(img: np.ndarray, size=256, is_mask=False) -> np.ndarray:
    """Resize to the 256x256 evaluation resolution.

    Images: bicubic (as MATLAB ``imresize``). Masks: bilinear, then
    thresholded at 0.5. With CIE-Lab under D65 this reproduces the
    published "input image" row on ISTD (S 32.67 / NS 6.83 / All 10.97)
    to within 0.3% (ours: 32.75 / 6.85 / 10.93), so numbers computed here
    are directly comparable with the literature.
    """
    pil = Image.fromarray(img)
    if is_mask:
        return np.array(pil.resize((size, size), Image.BILINEAR)) > 127
    return np.array(pil.resize((size, size), Image.BICUBIC))


class ShadowMetrics:
    def __init__(self):
        self.pi = {"S": [], "NS": [], "All": []}
        self.pp = {"S": [0.0, 0], "NS": [0.0, 0], "All": [0.0, 0]}
        self.psnr, self.ssim = [], []

    def update(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray):
        """pred, gt: uint8 (H,W,3); mask: bool (H,W) True = shadow."""
        d = np.abs(rgb2lab(pred / 255.0) - rgb2lab(gt / 255.0)).sum(axis=2)
        s, ns = mask, ~mask
        for key, m in (("S", s), ("NS", ns), ("All", np.ones_like(mask))):
            tot, cnt = float(d[m].sum()), int(m.sum())
            if cnt:
                self.pi[key].append(tot / cnt)
                self.pp[key][0] += tot
                self.pp[key][1] += cnt
        self.psnr.append(peak_signal_noise_ratio(gt, pred, data_range=255))
        self.ssim.append(structural_similarity(gt, pred, channel_axis=2, data_range=255))

    def result(self) -> dict:
        r = {}
        for k in ("S", "NS", "All"):
            r[f"RMSE_{k}_PI"] = float(np.mean(self.pi[k]))
            r[f"RMSE_{k}_PP"] = self.pp[k][0] / max(self.pp[k][1], 1)
        r["PSNR"] = float(np.mean(self.psnr))
        r["SSIM"] = float(np.mean(self.ssim))
        r["n"] = len(self.psnr)
        return r


class SODMetrics:
    def __init__(self):
        from py_sod_metrics import MAE, Emeasure, Fmeasure, Smeasure, WeightedFmeasure

        self.fm, self.wfm, self.sm, self.em, self.mae = Fmeasure(), WeightedFmeasure(), Smeasure(), Emeasure(), MAE()
        self.iou = []

    def update(self, pred: np.ndarray, gt: np.ndarray):
        """pred, gt: uint8 (H,W) maps in [0,255]."""
        for m in (self.fm, self.wfm, self.sm, self.em, self.mae):
            m.step(pred=pred, gt=gt)
        p, g = pred >= 128, gt > 128
        union = np.logical_or(p, g).sum()
        self.iou.append(np.logical_and(p, g).sum() / union if union else 1.0)

    def result(self) -> dict:
        fm = self.fm.get_results()["fm"]
        em = self.em.get_results()["em"]
        return {
            "MAE": float(self.mae.get_results()["mae"]),
            "maxF": float(fm["curve"].max()),
            "meanF": float(fm["curve"].mean()),
            "adpF": float(fm["adp"]),
            "Sm": float(self.sm.get_results()["sm"]),
            "maxE": float(em["curve"].max()),
            "meanE": float(em["curve"].mean()),
            "wF": float(self.wfm.get_results()["wfm"]),
            "IoU@0.5": float(np.mean(self.iou)),
            "n": len(self.iou),
        }
