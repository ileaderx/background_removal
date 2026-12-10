"""Build every number, table and figure of the manuscript from results/*.json.

    python scripts/make_paper_assets.py

Writes paper/generated/numbers.tex (LaTeX macros), paper/generated/table_*.tex
and paper/figures/*.pdf. Nothing in the paper's result sections is typed by
hand: re-running this script after new experiments updates the paper. Missing
results are rendered as "--" so a draft can be compiled at any time.

Published numbers used for context are copied from the cited papers and are
kept in PUBLISHED_* below with their source.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
GEN = os.path.join(ROOT, "paper", "generated")
FIG = os.path.join(ROOT, "paper", "figures")

# ----------------------------------------------------------------------------- published context
# ISTD, 256x256 setting: Guo et al. (AAAI 2023, ShadowFormer), Table 1. Params in M;
# S/NS/All are Lab "RMSE" (MAE); PSNR/SSIM on the whole image.
PUBLISHED_ISTD_256 = [
    # name, cite key, params (M), S, NS, All, PSNR, SSIM
    ("Guo et al.", "guo2013paired", None, 18.65, 7.76, 9.26, 23.08, 0.919),
    ("ST-CGAN", "wang2018stcgan", 31.8, 9.99, 6.05, 6.65, 27.44, 0.929),
    ("Mask-ShadowGAN", "hu2019maskshadowgan", 13.8, 12.67, 6.68, 7.41, None, None),
    ("DSC", "hu2020dsc", 22.3, 8.72, 5.04, 5.59, 29.00, 0.944),
    ("DHAN", "cun2020dhan", 21.8, 7.49, 5.30, 5.66, 29.11, 0.954),
    ("Fu et al.", "fu2021autoexposure", 186.5, 7.91, 5.51, 5.88, 27.19, 0.945),
    ("EMDN", "zhu2022emdn", 10.1, 8.29, 4.55, 5.09, 29.85, 0.960),
    ("ShadowFormer-S", "guo2023shadowformer", 2.4, 6.16, 3.90, 4.27, 31.81, 0.967),
    ("ShadowFormer-L", "guo2023shadowformer", 9.3, 5.96, 3.72, 4.09, 32.21, 0.968),
]
# LAB-Net (Yang et al. 2022), its own Table 1 (same input-image row as above).
PUBLISHED_LABNET = ("LAB-Net", "yang2022labnet", 0.93, 6.65, 4.49, 4.84, 30.49, 0.956)
# GFLOPs at 256x256 as reported in LAB-Net, Table 1 (10^9 "Flops").
PUBLISHED_GFLOPS = {"ST-CGAN": 17.88, "DSC": 123.47, "DHAN": 262.87, "Fu et al.": 160.32,
                    "EMDN": 56.13, "LAB-Net": 59.62}
PUBLISHED_INPUT_256 = (32.10, 7.09, 10.88, 20.56, 0.893)
# ISTD, original resolution (640x480): ShadowFormer, Table 1, "Original" rows.
PUBLISHED_ISTD_FULL = [
    ("ARGAN", "ding2019argan", None, 9.21, 6.27, 6.63, None, None),
    ("DHAN", "cun2020dhan", 21.8, 8.13, 5.94, 6.29, 27.88, 0.921),
    ("CANet", "chen2021canet", 358.2, 8.86, 6.07, 6.15, None, None),
    ("ShadowFormer-S", "guo2023shadowformer", 2.4, 6.93, 4.59, 4.96, 30.16, 0.934),
    ("ShadowFormer-L", "guo2023shadowformer", 9.3, 6.76, 4.44, 4.79, 30.47, 0.935),
]
PUBLISHED_INPUT_FULL = (33.23, 7.25, 11.35, 20.33, 0.874)
# DUTS-TE: Qin et al. (Pattern Recognition 2020, U^2-Net), Table 3:
# name, cite, model size (MB), maxF, MAE, weighted F, S-measure
PUBLISHED_DUTS = [
    ("BASNet", "qin2019basnet", 348.5, 0.860, 0.047, 0.803, 0.853),
    ("U$^2$-Net", "qin2020u2net", 176.3, 0.873, 0.044, 0.804, 0.861),
    ("U$^2$-Net$^\\dagger$ (small)", "qin2020u2net", 4.7, 0.852, 0.054, 0.763, 0.847),
]

# The baseline's budget is set in iterations: side by side on the CPU (2 threads each) one pix2pix
# iteration took about 1/2.66 of the time of one iteration of the proposed model, so the proposed
# model's training time corresponds to BASELINE_ITERS pix2pix iterations (scripts/experiments.sh).
BASELINE_ITERS = 14000


def baseline_minutes(iters):
    """Training time of the baseline at `iters` iterations, expressed on the proposed model's clock."""
    lite_min = get(load("shadow_lite_L.json"), "meta", "train_minutes")
    if iters is None or lite_min is None:
        return None
    return iters / BASELINE_ITERS * lite_min


ABLATIONS = [  # run name, description
    ("abl_full", "Full model"),
    ("abl_no_pretrained", "w/o ImageNet pre-training"),
    ("abl_rgb", "RGB output instead of maps"),
    ("abl_no_adv", "w/o adversarial loss"),
    ("abl_no_modeB", "w/o mode B (single resolution)"),
    ("abl_no_attention", "w/o ECA attention"),
    ("abl_small", "MobileNetV3-Small encoder"),
]


# ----------------------------------------------------------------------------- helpers
def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def get(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def f(x, nd=2, dash="--"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return dash
    return f"{x:,.{nd}f}"


def fint(x):
    return "--" if x is None else f"{int(round(x)):,}"


def bold_best(cells, values, lower=True):
    """Bold the best of the non-None values (cells are pre-formatted strings); values that are
    equal once rounded for display are all bold."""
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return cells
    best = min(vals) if lower else max(vals)
    best_cell = next(c for c, v in zip(cells, values) if v is not None and abs(v - best) < 1e-12)
    return [f"\\textbf{{{c}}}" if v is not None and c == best_cell else c for c, v in zip(cells, values)]


def shadow_row(res, mode="protocol"):
    r = get(res, "results", mode)
    if r is None:
        return [None] * 5
    return [r["RMSE_S_PP"], r["RMSE_NS_PP"], r["RMSE_All_PP"], r["PSNR"], r["SSIM"]]


def write(name, text):
    os.makedirs(GEN, exist_ok=True)
    with open(os.path.join(GEN, name), "w") as fh:
        fh.write(text)
    print("wrote", os.path.relpath(os.path.join(GEN, name), ROOT))


def complexity():
    """Params/MACs from results/benchmark.json, else computed directly."""
    bench = load("benchmark.json")
    if bench:
        c = bench["complexity"]
        return {
            "p2p": c["pix2pix_G (thesis)"], "lite": c["lite_L_G shadow (proposed)"],
            "lite_matte": c["lite_L_G matte (proposed)"], "lite_s": c["lite_S_G shadow"],
            "p2p_D": c["pix2pix_D (thesis)"], "lite_D": c["lite_D (proposed)"],
        }
    import torch

    from deshade.models import LitePatchDiscriminator, Pix2PixDiscriminator, Pix2PixGenerator, build_lite
    from deshade.models import count_parameters
    from deshade.train_utils import count_macs

    def row(m, *inp):
        return {"params_M": count_parameters(m) / 1e6, "GMACs_256": count_macs(m.eval(), *inp) / 1e9}

    x = torch.rand(1, 3, 256, 256)
    return {
        "p2p": row(Pix2PixGenerator(), x), "lite": row(build_lite("shadow", "large", pretrained=False), x),
        "lite_matte": row(build_lite("matte", "large", pretrained=False), x),
        "lite_s": row(build_lite("shadow", "small", pretrained=False), x),
        "p2p_D": row(Pix2PixDiscriminator(), x, x), "lite_D": row(LitePatchDiscriminator(), x, x),
    }


def eca_params():
    """Number of parameters of the ECA attention modules of the proposed generator."""
    try:
        from deshade.models.lite import LiteGenerator
    except ImportError:
        return None

    def n(att):
        return sum(p.numel() for p in LiteGenerator(task="shadow", attention=att, pretrained=False).parameters())

    return n(True) - n(False)


def macs_at(h, w, base_gmacs):
    """MACs of a fully convolutional network scale with the pixel count."""
    return base_gmacs * h * w / (256 * 256)


def curve(run):
    """(train_minutes, iters, protocol All, S, NS) for every evaluated snapshot of a run and its
    final model, ordered by training time."""
    pts = {}
    files = sorted(glob.glob(os.path.join(RES, f"curve_{run}_snapshot_*.json"))) + [os.path.join(RES, f"{run}.json")]
    for p in files:
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        m, r = d.get("meta") or {}, get(d, "results", "protocol")
        if r and m.get("train_minutes") is not None:
            pts[m["iters"]] = (m["train_minutes"], m["iters"], r["RMSE_All_PP"], r["RMSE_S_PP"], r["RMSE_NS_PP"])
    return sorted(pts.values())


# ----------------------------------------------------------------------------- numbers
def numbers(cx):
    ident = load("shadow_identity.json")
    lite = load("shadow_lite_L.json")
    p2p = load("shadow_pix2pix.json")
    matte = load("matte_lite_L.json")
    bench = load("benchmark.json")
    onnx_s = load("onnx_shadow_fp32.json")
    onnx_m = load("onnx_matte_fp32.json")

    lite_min = get(lite, "meta", "train_minutes")
    eq = p2p  # the baseline gets the same budget (iterations matched to the proposed model's time)
    m = {}
    m["LiteParams"] = f(cx["lite"]["params_M"], 2)
    m["LiteGMACs"] = f(cx["lite"]["GMACs_256"], 2)
    m["LiteSmallParams"] = f(cx["lite_s"]["params_M"], 2)
    m["EcaParams"] = fint(eca_params())
    m["LiteSmallGMACs"] = f(cx["lite_s"]["GMACs_256"], 2)
    m["PixParams"] = f(cx["p2p"]["params_M"], 1)
    m["PixGMACs"] = f(cx["p2p"]["GMACs_256"], 2)
    m["ParamRatio"] = f(cx["p2p"]["params_M"] / cx["lite"]["params_M"], 0)
    m["MacRatio"] = f(cx["p2p"]["GMACs_256"] / cx["lite"]["GMACs_256"], 0)
    m["LiteDParams"] = f(cx["lite_D"]["params_M"], 2)
    m["PixDParams"] = f(cx["p2p_D"]["params_M"], 2)
    m["LiteTrainHours"] = f(lite_min / 60, 1) if lite_min else "--"
    m["LiteTrainMinutes"] = fint(lite_min)
    m["LiteIters"] = fint(get(lite, "meta", "iters"))
    m["MatteTrainHours"] = f(get(matte, "meta", "train_minutes") / 60, 1) if get(matte, "meta", "train_minutes") else "--"
    m["MatteIters"] = fint(get(matte, "meta", "iters"))
    m["MatteTrainMinutes"] = fint(get(matte, "meta", "train_minutes"))
    s, ns, al, ps, ss = shadow_row(lite)
    m.update(LiteS=f(s), LiteNS=f(ns), LiteAll=f(al), LitePSNR=f(ps), LiteSSIM=f(ss, 3))
    s, ns, al, ps, ss = shadow_row(lite, "decoupled")
    m.update(LiteFullS=f(s), LiteFullNS=f(ns), LiteFullAll=f(al), LiteFullPSNR=f(ps), LiteFullSSIM=f(ss, 3))
    s, ns, al, ps, ss = shadow_row(eq)
    m.update(PixEqS=f(s), PixEqNS=f(ns), PixEqAll=f(al), PixEqPSNR=f(ps), PixEqSSIM=f(ss, 3))
    m["PixEqMinutes"] = fint(baseline_minutes(get(eq, "meta", "iters")))
    m["PixEqIters"] = fint(get(eq, "meta", "iters"))
    m["PixWallMinutes"] = fint(get(eq, "meta", "train_minutes"))  # wall clock in the (slower) session it ran in
    m["BaselineIters"] = fint(BASELINE_ITERS)
    ls, _, lal, _, _ = shadow_row(lite)
    m["SGainPct"] = fint(100 * (s - ls) / s) if s and ls else "--"
    m["AllGainPct"] = fint(100 * (al - lal) / al) if al and lal else "--"
    # image-by-image comparison with pix2pix (scripts/paired_test.py)
    paired = load("paired_shadow.json")

    def p_expr(p):  # math-mode text for a p-value
        if p is None:
            return "p=?"
        return "p<0.001" if p < 0.001 else f"p={p:.3f}"

    for tag, setting in (("", "protocol"), ("Fr", "fullres")):
        t = get(paired, "settings", setting, "tests", "All")
        m[f"Pair{tag}BetterAll"] = fint(get(t, "b_better")) if t else "--"
        m[f"Pair{tag}PAll"] = p_expr(get(t, "wilcoxon_p") if t else None)
    m["PairN"] = fint(get(paired, "n")) if paired else "--"
    m["PairPBoth"] = (f"${m['PairPAll']}$ in both settings" if m["PairPAll"] == m["PairFrPAll"]
                      else f"${m['PairPAll']}$ and ${m['PairFrPAll']}$")
    # best evaluated state (snapshot or final model) of each run; GAN training fluctuates
    p2p_curve, lite_curve = curve("shadow_pix2pix"), curve("shadow_lite_L")
    best_p = min(p2p_curve, key=lambda pt: pt[2]) if p2p_curve else None
    best_l = min(lite_curve, key=lambda pt: pt[2]) if lite_curve else None
    m["PixBestAll"] = f(best_p[2]) if best_p else "--"
    m["PixBestS"] = f(best_p[3]) if best_p else "--"
    m["PixBestIters"] = fint(best_p[1]) if best_p else "--"
    m["LiteBestAll"] = f(best_l[2]) if best_l else "--"
    m["LiteBestS"] = f(best_l[3]) if best_l else "--"
    m["LiteBestIters"] = fint(best_l[1]) if best_l else "--"
    # earliest evaluated state of the proposed model that is better than every evaluated state of
    # the baseline (its best snapshot, or its final model if no snapshot was evaluated)
    ref = best_p[2] if best_p else al
    beat = [pt for pt in lite_curve if ref is not None and pt[2] < ref]
    m["LiteBeatMinutes"] = fint(beat[0][0]) if beat else "--"
    m["LiteBeatIters"] = fint(beat[0][1]) if beat else "--"
    m["LiteBeatAll"] = f(beat[0][2]) if beat else "--"
    m["LiteScheduledIters"] = fint(get(lite, "train_args", "iters"))
    m["MatteScheduledIters"] = fint(get(matte, "train_args", "iters"))
    # the other full-resolution settings (Table fullres)
    s, ns, al, ps, ss = shadow_row(lite, "bicubic")
    m.update(LiteBicAll=f(al), LiteBicPSNR=f(ps), LiteBicSSIM=f(ss, 3))
    s, ns, al, ps, ss = shadow_row(lite, "direct")
    m.update(LiteDirAll=f(al), LiteDirPSNR=f(ps), LiteDirSSIM=f(ss, 3))
    s, ns, al, ps, ss = shadow_row(eq, "bicubic")
    m.update(PixBicS=f(s), PixBicAll=f(al), PixBicPSNR=f(ps), PixBicSSIM=f(ss, 3))
    m["MaskGanParamRatio"] = f(13.8 / cx["lite"]["params_M"], 0)
    s, ns, al, ps, ss = shadow_row(ident)
    m.update(IdS=f(s), IdNS=f(ns), IdAll=f(al), IdPSNR=f(ps), IdSSIM=f(ss, 3))
    s, ns, al, ps, ss = shadow_row(ident, "decoupled")
    m.update(IdFullS=f(s), IdFullNS=f(ns), IdFullAll=f(al), IdFullPSNR=f(ps), IdFullSSIM=f(ss, 3))
    mg = get(matte, "results", "guided")
    m["MatteMaxF"] = f(get(mg, "maxF"), 3)
    m["MatteMAE"] = f(get(mg, "MAE"), 3)
    m["MatteSm"] = f(get(mg, "Sm"), 3)
    m["MatteWF"] = f(get(mg, "wF"), 3)
    m["MatteMeanF"] = f(get(mg, "meanF"), 3)
    mb_ = get(matte, "results", "bilinear")
    m["MatteBilMaxF"] = f(get(mb_, "maxF"), 3)
    m["MatteBilMAE"] = f(get(mb_, "MAE"), 3)
    m["MatteBilSm"] = f(get(mb_, "Sm"), 3)
    m["MatteParams"] = f(cx["lite_matte"]["params_M"], 2)
    m["OnnxShadowMB"] = f(get(onnx_s, "bytes") / 2**20, 1) if onnx_s else "--"
    m["OnnxMatteMB"] = f(get(onnx_m, "bytes") / 2**20, 1) if onnx_m else "--"
    matte_mb = get(onnx_m, "bytes") / 2**20 if onnx_m else None
    m["BasnetSizeRatio"] = f(PUBLISHED_DUTS[0][2] / matte_mb, 0) if matte_mb else "--"
    m["UtwoSizeRatio"] = f(PUBLISHED_DUTS[1][2] / matte_mb, 0) if matte_mb else "--"
    # accuracy of the deployed ONNX models (FP32 and dynamically quantised INT8)
    onnx_s8, onnx_m8 = load("onnx_shadow_int8.json"), load("onnx_matte_int8.json")
    m["OnnxShadowIntMB"] = f(get(onnx_s8, "bytes") / 2**20, 1) if onnx_s8 else "--"
    m["OnnxMatteIntMB"] = f(get(onnx_m8, "bytes") / 2**20, 1) if onnx_m8 else "--"
    m["IntSizeRatio"] = f(get(onnx_s, "bytes") / get(onnx_s8, "bytes"), 1) if onnx_s and onnx_s8 else "--"
    m["OnnxAll"] = f(get(onnx_s, "results", "protocol", "RMSE_All_PP"))
    m["OnnxFullAll"] = f(get(onnx_s, "results", "fullres", "RMSE_All_PP"))
    m["IntAll"] = f(get(onnx_s8, "results", "protocol", "RMSE_All_PP"))
    m["IntFullAll"] = f(get(onnx_s8, "results", "fullres", "RMSE_All_PP"))
    m["IntFullPSNR"] = f(get(onnx_s8, "results", "fullres", "PSNR"))
    m["OnnxMatteMaxF"] = f(get(onnx_m, "results", "guided", "maxF"), 3)
    m["IntMatteMaxF"] = f(get(onnx_m8, "results", "guided", "maxF"), 3)
    m["IntMatteMAE"] = f(get(onnx_m8, "results", "guided", "MAE"), 3)
    # computation relative to published methods (GFLOPs = 2 x MACs)
    lite_gflops = 2 * cx["lite"]["GMACs_256"]
    m["LiteGFLOPs"] = f(lite_gflops, 2)
    m["StcganParamRatio"] = f(31.8 / cx["lite"]["params_M"], 0)
    m["StcganFlopRatio"] = f(PUBLISHED_GFLOPS["ST-CGAN"] / lite_gflops, 0)
    m["LabnetFlopRatio"] = f(PUBLISHED_GFLOPS["LAB-Net"] / lite_gflops, 0)
    m["EmdnFlopRatio"] = f(PUBLISHED_GFLOPS["EMDN"] / lite_gflops, 0)
    # end-to-end latency, 1 thread, FP32 decoupled engine
    e2e = get(bench, "latency", "1_threads", "end_to_end")
    m["EteVGA"] = fint(get(e2e, "640x480", "proposed decoupled (fp32)", "median_ms"))
    m["EteTwelve"] = fint(get(e2e, "4000x3000 (12 MP)", "proposed decoupled (fp32)", "median_ms"))
    m["EteVGAFour"] = fint(get(bench, "latency", "4_threads", "end_to_end", "640x480", "proposed decoupled (fp32)", "median_ms"))
    m["EteTwelveFour"] = fint(get(bench, "latency", "4_threads", "end_to_end", "4000x3000 (12 MP)",
                                  "proposed decoupled (fp32)", "median_ms"))
    m["MemTwelve"] = fint(get(e2e, "4000x3000 (12 MP)", "proposed decoupled (fp32) memory", "peak_extra_MB"))
    m["EtePixVGA"] = fint(get(e2e, "640x480", "thesis pix2pix@256 + bicubic", "median_ms"))
    m["EtePixTwelve"] = fint(get(e2e, "4000x3000 (12 MP)", "thesis pix2pix@256 + bicubic", "median_ms"))
    e2e4 = get(bench, "latency", "4_threads", "end_to_end")
    m["EtePixVGAFour"] = fint(get(e2e4, "640x480", "thesis pix2pix@256 + bicubic", "median_ms"))
    m["EtePixTwelveFour"] = fint(get(e2e4, "4000x3000 (12 MP)", "thesis pix2pix@256 + bicubic", "median_ms"))
    m["EteIntVGA"] = fint(get(e2e, "640x480", "proposed decoupled (int8)", "median_ms"))
    m["EteDirectVGA"] = fint(get(e2e, "640x480", "proposed direct full-res (network only)", "median_ms"))
    m["EteDirectVGAFour"] = fint(get(e2e4, "640x480", "proposed direct full-res (network only)", "median_ms"))
    bd = get(e2e, "4000x3000 (12 MP)", "proposed decoupled (fp32) breakdown")
    m["UpShareTwelve"] = fint(100 * bd["upsample_ms"] / bd["total_ms"]) if bd else "--"
    # network only, 256x256, ONNX Runtime
    def net(th, key):
        return get(bench, "latency", f"{th}_threads", "onnxruntime", key, "median_ms")
    n1, p1 = net(1, "lite_L_shadow_fp32@256x256"), net(1, "pix2pix_G@256x256")
    n4, p4 = net(4, "lite_L_shadow_fp32@256x256"), net(4, "pix2pix_G@256x256")
    m["NetLiteOne"], m["NetPixOne"] = f(n1, 1), f(p1, 1)
    m["NetLiteFour"], m["NetPixFour"] = f(n4, 1), f(p4, 1)
    m["NetIntOne"] = f(net(1, "lite_L_shadow_int8@256x256"), 1)
    m["NetIntFour"] = f(net(4, "lite_L_shadow_int8@256x256"), 1)
    m["NetSpeedupOne"] = f(p1 / n1, 1) if n1 and p1 else "--"
    m["NetSpeedupFour"] = f(p4 / n4, 1) if n4 and p4 else "--"
    cpu = get(bench, "machine", "cpu") or "a 4-core x86-64 CPU"
    m["CPUName"] = cpu.replace("(R)", "").replace("(TM)", "").replace("  ", " ").replace("_", "\\_")
    m["CPUCount"] = str(get(bench, "machine", "logical_cpus") or 4)
    abl = [get(load(f"{r}.json"), "meta", "train_minutes") for r, _ in ABLATIONS]
    abl = [a for a in abl if a]
    m["AblMinutes"] = fint(np.mean(abl)) if abl else "--"
    m["AblMinMinutes"] = fint(min(abl)) if abl else "--"
    # every ablation number, e.g. \AblRgbAll (protocol) and \AblNoModeBFrS (full resolution, decoupled)
    tags = {"abl_full": "Full", "abl_no_pretrained": "NoPre", "abl_rgb": "Rgb", "abl_no_adv": "NoAdv",
            "abl_no_modeB": "NoModeB", "abl_no_attention": "NoAtt", "abl_small": "Small"}
    for run, tag in tags.items():
        d = load(f"{run}.json")
        for mode, suffix in (("protocol", ""), ("decoupled", "Fr")):
            s_, ns_, al_, ps_, _ = shadow_row(d, mode)
            m[f"Abl{tag}{suffix}S"], m[f"Abl{tag}{suffix}NS"] = f(s_), f(ns_)
            m[f"Abl{tag}{suffix}All"], m[f"Abl{tag}{suffix}PSNR"] = f(al_), f(ps_)
        m[f"Abl{tag}Minutes"] = fint(get(d, "meta", "train_minutes"))
    m["AblMaxMinutes"] = fint(max(abl)) if abl else "--"
    lines = ["% Generated by scripts/make_paper_assets.py -- do not edit."]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    write("numbers.tex", "\n".join(lines) + "\n")
    return m, eq


# ----------------------------------------------------------------------------- tables
def table_main(cx, eq):
    ident, lite, p2p = load("shadow_identity.json"), load("shadow_lite_L.json"), load("shadow_pix2pix.json")
    rows = [
        ("Input image", None, None, None, None, shadow_row(ident)),
        ("pix2pix \\citep{alborom2024thesis}", cx["p2p"], get(p2p, "meta"), 1, True, shadow_row(p2p)),
        ("Proposed", cx["lite"], get(lite, "meta"), 8, False, shadow_row(lite)),
    ]
    metric_cols = list(zip(*[r[5] for r in rows[1:]]))  # best among models, not the input
    best = []
    for j, vals in enumerate(metric_cols):
        cells = [f(v, 3 if j == 4 else 2) for v in vals]
        best.append(bold_best(cells, list(vals), lower=j < 3))
    out = []
    for i, (name, c, meta, bs, is_p2p, met) in enumerate(rows):
        if i == 0:
            mets = [f(v, 3 if j == 4 else 2) for j, v in enumerate(met)]
            out.append(f"{name} & -- & -- & -- & -- & " + " & ".join(mets) + " \\\\")
            out.append("\\midrule")
            continue
        it = get(meta, "iters")
        mets = [best[j][i - 1] for j in range(5)]
        minutes = baseline_minutes(it) if is_p2p else get(meta, "train_minutes")
        out.append(f"{name} & {f(c['params_M'])} & {f(c['GMACs_256'])} & "
                   f"{fint(it)}$\\times${bs} & {fint(minutes)} & " + " & ".join(mets) + " \\\\")
    body = "\n".join(out)
    write("table_main.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Thesis baseline versus the proposed model on the ISTD test set (540 images, $256\times256$
protocol). S, NS and All are Lab errors in the shadow region, the non-shadow region and the whole image
(lower is better); PSNR and SSIM are computed on RGB images. Iterations are given as iterations
$\times$ batch size. Both models have the same training budget on the same CPU with 2 threads: the
baseline's iterations take as long as the proposed model's {fint(get(lite, "meta", "train_minutes"))}~minutes
(Section~\ref{{sec:protocols}}).}}
\label{{tab:main}}
\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
Model & Params (M) & GMACs & Iterations & Train (min) & S$\downarrow$ & NS$\downarrow$ & All$\downarrow$ & PSNR$\uparrow$ & SSIM$\uparrow$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_sota(cx, eq):
    lite, p2p = load("shadow_lite_L.json"), load("shadow_pix2pix.json")
    ident = load("shadow_identity.json")

    def row(name, cite, params, gflops, s, ns, al, ps, ss=None, emph=False):
        cells = [name + (f" \\citep{{{cite}}}" if cite else ""), f(params, 2 if params and params < 10 else 1),
                 f(gflops), f(s), f(ns), f(al), f(ps)]
        if emph:
            cells = [f"\\textbf{{{c}}}" if c != "--" else c for c in cells]
        return " & ".join(cells) + " \\\\"

    out = [row("Input image (reported)", None, None, None, *PUBLISHED_INPUT_256)]
    s, ns, al, ps, ss = shadow_row(ident)
    out.append(row("Input image (our evaluation code)", None, None, None, s, ns, al, ps, ss))
    out.append("\\midrule")
    for name, cite, params, s, ns, al, ps, ss in PUBLISHED_ISTD_256[:7]:
        out.append(row(name, cite, params, PUBLISHED_GFLOPS.get(name), s, ns, al, ps, ss))
    name, cite, params, s, ns, al, ps, ss = PUBLISHED_LABNET
    out.append(row(name, cite, params, PUBLISHED_GFLOPS.get(name), s, ns, al, ps, ss))
    for name, cite, params, s, ns, al, ps, ss in PUBLISHED_ISTD_256[7:]:
        out.append(row(name, cite, params, PUBLISHED_GFLOPS.get(name), s, ns, al, ps, ss))
    out.append("\\midrule")
    out.append(row("pix2pix (thesis), re-trained here", None, cx["p2p"]["params_M"], 2 * cx["p2p"]["GMACs_256"],
                   *shadow_row(p2p)))
    out.append(row("Proposed", None, cx["lite"]["params_M"], 2 * cx["lite"]["GMACs_256"], *shadow_row(lite),
                   emph=True))
    body = "\n".join(out)
    write("table_sota.tex", rf"""\begin{{table}}[t]
\centering
\caption{{The proposed model among published shadow removal methods on ISTD ($256\times256$ setting).
Published errors, PSNR and parameter counts are taken from \citet{{guo2023shadowformer}} (Table~1),
except LAB-Net, from \citet{{yang2022labnet}}; GFLOPs are those reported by \citet{{yang2022labnet}}. For our
two rows GFLOPs are $2\times$ the counted multiply--accumulates. SSIM is omitted because its
implementations differ between papers. All published methods were trained on GPUs; our models were
trained for two hours on two CPU threads. The proposed model is shown in bold to locate it, not because
its values are the best.}}
\label{{tab:sota}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Method & Params (M) & GFLOPs & S$\downarrow$ & NS$\downarrow$ & All$\downarrow$ & PSNR$\uparrow$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_fullres(cx):
    ident, lite, p2p = load("shadow_identity.json"), load("shadow_lite_L.json"), load("shadow_pix2pix.json")
    onnx = load("onnx_shadow_fp32.json")
    onnx8 = load("onnx_shadow_int8.json")
    g = cx["lite"]["GMACs_256"]
    rows = [
        ("pix2pix (thesis), $256^2$ + bicubic", cx["p2p"]["GMACs_256"], shadow_row(p2p, "bicubic")),
        ("Proposed, $256^2$ + bicubic", g, shadow_row(lite, "bicubic")),
        ("Proposed, direct ($640\\times480$)", macs_at(480, 640, g), shadow_row(lite, "direct")),
        ("Proposed, decoupled (PyTorch)", macs_at(192, 256, g), shadow_row(lite, "decoupled")),
        ("Proposed, decoupled (ONNX FP32, deployed)", macs_at(192, 256, g), shadow_row(onnx, "fullres")),
        ("Proposed, decoupled (ONNX INT8)", macs_at(192, 256, g), shadow_row(onnx8, "fullres")),
    ]
    cols = list(zip(*[r[2] for r in rows]))
    bests = [bold_best([f(v, 3 if j == 4 else 2) for v in vals], list(vals), lower=j < 3) for j, vals in enumerate(cols)]
    out = []
    s, ns, al, ps, ss = shadow_row(ident, "decoupled")
    out.append(f"Input image & -- & {f(s)} & {f(ns)} & {f(al)} & {f(ps)} & {f(ss, 3)} \\\\")
    out.append("\\midrule")
    for i, (name, gm, _) in enumerate(rows):
        out.append(f"{name} & {f(gm)} & " + " & ".join(bests[j][i] for j in range(5)) + " \\\\")
    out.append("\\midrule")
    out.append("\\multicolumn{7}{l}{\\textit{Published, original resolution \\citep{guo2023shadowformer}}} \\\\")
    s, ns, al, ps, ss = PUBLISHED_INPUT_FULL
    out.append(f"Input image (reported) & -- & {f(s)} & {f(ns)} & {f(al)} & {f(ps)} & -- \\\\")
    for name, cite, params, s, ns, al, ps, ss in PUBLISHED_ISTD_FULL:
        out.append(f"{name} \\citep{{{cite}}} & -- & {f(s)} & {f(ns)} & {f(al)} & {f(ps)} & -- \\\\")
    body = "\n".join(out)
    write("table_fullres.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Shadow removal at the original ISTD resolution ($640\times480$). GMACs are those of the network
for one image. ``Decoupled'' runs the network on a $256\times192$ copy and transfers the maps with the fast
guided filter. SSIM is given for our experiments only, as implementations differ between papers. In each
column, the best of the pipelines run here is in bold.}}
\label{{tab:fullres}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Setting & GMACs & S$\downarrow$ & NS$\downarrow$ & All$\downarrow$ & PSNR$\uparrow$ & SSIM$\uparrow$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_matte(cx):
    matte = load("matte_lite_L.json")
    onnx, onnx8 = load("onnx_matte_fp32.json"), load("onnx_matte_int8.json")
    mb = cx["lite_matte"]["params_M"] * 1e6 * 4 / 2**20  # FP32 size from the parameter count
    if onnx:
        mb = onnx["bytes"] / 2**20
    mb8 = onnx8["bytes"] / 2**20 if onnx8 else None

    def ours(name, size, r, emph=False):
        cells = [name, f(size, 1), f(get(r, "maxF"), 3), f(get(r, "MAE"), 3), f(get(r, "wF"), 3), f(get(r, "Sm"), 3),
                 f(get(r, "meanE"), 3)]
        if emph:
            cells = [f"\\textbf{{{c}}}" if c != "--" else c for c in cells]
        return " & ".join(cells) + " \\\\"

    out = []
    for name, cite, size, mf, mae, wf, sm in PUBLISHED_DUTS:
        out.append(f"{name} \\citep{{{cite}}} & {f(size, 1)} & {f(mf, 3)} & {f(mae, 3)} & {f(wf, 3)} & {f(sm, 3)} & -- \\\\")
    out.append("\\midrule")
    out.append(ours("Proposed, guided upsampling", mb, get(matte, "results", "guided")))
    out.append(ours("Proposed, bilinear upsampling", mb, get(matte, "results", "bilinear")))
    out.append(ours("Proposed, guided (ONNX FP32, deployed)", mb, get(onnx, "results", "guided")))
    out.append(ours("Proposed, guided (ONNX INT8)", mb8, get(onnx8, "results", "guided")))
    body = "\n".join(out)
    write("table_matte.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Background removal on DUTS-TE (5,019 images). The alpha matte is predicted at $256\times256$ and
upsampled to the original image size. Published results are from \citet{{qin2020u2net}} (Table~3); sizes
are model file sizes (FP32 except for the INT8 row). $F^{{\max}}_\beta$: maximum F-measure; $F^w_\beta$: weighted F-measure; $S_m$:
S-measure; $E_m$: mean E-measure.}}
\label{{tab:matte}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Method & Size (MB) & $F^{{\max}}_\beta\uparrow$ & MAE$\downarrow$ & $F^w_\beta\uparrow$ & $S_m\uparrow$ & $E_m\uparrow$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_ablation(cx):
    rows = []
    for run, desc in ABLATIONS:
        d = load(f"{run}.json")
        a = get(d, "train_args") or {}
        small = a.get("size") == "small" or run == "abl_small"
        c = cx["lite_s"] if small else cx["lite"]
        rows.append((desc, c, shadow_row(d), shadow_row(d, "decoupled")))
    cols_p = list(zip(*[r[2] for r in rows]))
    cols_d = list(zip(*[r[3] for r in rows]))
    bp = [bold_best([f(v) for v in cols_p[j]], list(cols_p[j])) for j in range(3)]
    bd = [bold_best([f(v) for v in cols_d[j]], list(cols_d[j])) for j in range(3)]
    out = []
    for i, (desc, c, p, dcp) in enumerate(rows):
        out.append(f"{desc} & {f(c['params_M'])} & "
                   + " & ".join(bp[j][i] for j in range(3)) + " & " + " & ".join(bd[j][i] for j in range(3)) + " \\\\")
        if i == 0:
            out.append("\\midrule")
    body = "\n".join(out)
    write("table_ablation.tex", rf"""\begin{{table}}[t]
\centering
\caption{{Ablation study on ISTD. Every variant is trained with the same short schedule (2,000 iterations,
batch 8) and evaluated at the $256\times256$ protocol and at full resolution with the decoupled pipeline
(for the RGB variant, which predicts no maps, its output is upsampled bilinearly).
The MobileNetV3-Small variant needs {f(cx["lite_s"]["GMACs_256"])}~GMACs at $256\times256$; all other
variants need {f(cx["lite"]["GMACs_256"])}~GMACs. Lower is better; the best value of each column is in bold.}}
\label{{tab:ablation}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{$256\times256$ protocol}} & \multicolumn{{3}}{{c}}{{full resolution}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
Variant & Params (M) & S$\downarrow$ & NS$\downarrow$ & All$\downarrow$ & S$\downarrow$ & NS$\downarrow$ & All$\downarrow$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_speed(cx):
    bench = load("benchmark.json")
    lat = get(bench, "latency") or {}
    sizes = get(bench, "onnx_file_MB") or {}

    def ms(th, *keys):
        return get(lat, f"{th}_threads", *keys, "median_ms")

    rows = [
        ("pix2pix (thesis)", sizes.get("pix2pix"),
         [ms(t, "onnxruntime", "pix2pix_G@256x256") for t in (1, 4)],
         [ms(t, "end_to_end", "640x480", "thesis pix2pix@256 + bicubic") for t in (1, 4)],
         [ms(t, "end_to_end", "4000x3000 (12 MP)", "thesis pix2pix@256 + bicubic") for t in (1, 4)]),
        ("Proposed, FP32", sizes.get("shadow_fp32"),
         [ms(t, "onnxruntime", "lite_L_shadow_fp32@256x256") for t in (1, 4)],
         [ms(t, "end_to_end", "640x480", "proposed decoupled (fp32)") for t in (1, 4)],
         [ms(t, "end_to_end", "4000x3000 (12 MP)", "proposed decoupled (fp32)") for t in (1, 4)]),
        ("Proposed, INT8", sizes.get("shadow_int8"),
         [ms(t, "onnxruntime", "lite_L_shadow_int8@256x256") for t in (1, 4)],
         [ms(t, "end_to_end", "640x480", "proposed decoupled (int8)") for t in (1, 4)],
         [ms(t, "end_to_end", "4000x3000 (12 MP)", "proposed decoupled (int8)") for t in (1, 4)]),
        ("Proposed, direct", sizes.get("shadow_fp32"),
         [None, None],
         [ms(t, "end_to_end", "640x480", "proposed direct full-res (network only)") for t in (1, 4)],
         [None, None]),
    ]
    out = []
    for name, size, net, vga, mp12 in rows:
        cells = [name, f(size, 1)] + [fint(v) for v in net + vga + mp12]
        out.append(" & ".join(cells) + " \\\\")
    body = "\n".join(out)
    cpu = (get(bench, "machine", "cpu") or "CPU").replace("(R)", "").replace("(TM)", "").replace("_", "\\_")
    write("table_speed.tex", rf"""\begin{{table}}[t]
\centering
\caption{{ONNX file size and CPU latency in milliseconds (median) with ONNX Runtime on {cpu}, with 1
and 4 threads. ``Network'' is one $256\times256$ forward pass; the other columns give the time from an
RGB photograph to the full-resolution result, including resizing, inference and upsampling (the thesis
pipeline upsamples its $256\times256$ output bicubically). ``Direct'' runs the proposed network on the
full $640\times480$ image (network time only).}}
\label{{tab:speed}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
& & \multicolumn{{2}}{{c}}{{Network $256^2$}} & \multicolumn{{2}}{{c}}{{$640\times480$ result}} & \multicolumn{{2}}{{c}}{{12\,MP result}} \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
Model & MB & 1 thr. & 4 thr. & 1 thr. & 4 thr. & 1 thr. & 4 thr. \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ----------------------------------------------------------------------------- figures
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"


def mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    return plt


def fig_convergence():
    p2p, lite = curve("shadow_pix2pix"), curve("shadow_lite_L")
    if not p2p and not lite:
        return
    ident = load("shadow_identity.json")
    plt = mpl()
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ends = []
    p2p = [(baseline_minutes(p[1]),) + tuple(p[1:]) for p in p2p]
    for pts, color, marker, label in ((p2p, ORANGE, "s", "pix2pix (thesis)"), (lite, BLUE, "o", "Proposed")):
        if not pts or pts[0][0] is None:
            continue
        x = [p[0] for p in pts]
        y = [p[2] for p in pts]
        ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(x, y, linestyle="none", marker=marker, markersize=5.5, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ends.append((x[-1], y[-1], label))
    if ident:
        yi = ident["results"]["protocol"]["RMSE_All_PP"]
        ax.axhline(yi, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.text(0.99, yi, "unprocessed input", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                color=INK2, fontsize=7.5)
    for x, y, label in ends:
        ax.annotate(f"{label}\n{y:.2f}", (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    ha="left", color=INK, fontsize=7.5)
    xmax = max(e[0] for e in ends) if ends else 1
    ax.set_xlim(0, xmax * 1.22)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("CPU training time (minutes, 2 threads)")
    ax.set_ylabel("ISTD error, whole image (Lab)")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "convergence.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIG, "convergence.png"), dpi=200)
    plt.close(fig)
    print("wrote paper/figures/convergence.pdf")


# label offsets (points) for the published methods in the efficiency figure, to avoid collisions
_LABEL_OFFSET = {"DHAN": (5, 4), "DSC": (5, -9), "ShadowFormer-L": (5, 3), "ShadowFormer-S": (5, 3),
                 "EMDN": (5, 3), "Fu et al.": (-8, 6), "ST-CGAN": (5, 3), "Mask-ShadowGAN": (5, 3), "LAB-Net": (5, 3)}


def fig_efficiency(cx):
    """ISTD whole-image error against parameters (left) and GFLOPs (right), log scales. Published
    errors and parameters from ShadowFormer's Table 1 (LAB-Net from its own paper); GFLOPs as
    reported by LAB-Net; our two models measured here (GFLOPs = 2 x MACs)."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    lite, p2p = load("shadow_lite_L.json"), load("shadow_pix2pix.json")
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    pub = [r for r in PUBLISHED_ISTD_256 if r[2]] + [PUBLISHED_LABNET]
    ours = []
    if p2p:
        ours.append(("pix2pix (thesis)", cx["p2p"]["params_M"], 2 * cx["p2p"]["GMACs_256"], shadow_row(p2p)[2],
                     ORANGE, "s"))
    if lite:
        ours.append(("Proposed", cx["lite"]["params_M"], 2 * cx["lite"]["GMACs_256"], shadow_row(lite)[2], BLUE, "o"))
    for k, ax in enumerate(axes):
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for name, _, params, s_, ns, al, _, _ in pub:
            x = params if k == 0 else PUBLISHED_GFLOPS.get(name)
            if x is None:
                continue
            ax.plot(x, al, linestyle="none", marker="o", markersize=5, markerfacecolor=GRAY,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            dx, dy = _LABEL_OFFSET.get(name, (5, 3))
            ax.annotate(name, (x, al), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=INK2,
                        ha="right" if dx < 0 else "left")
        for name, params, gflops, al, color, marker in ours:
            if al is None:
                continue
            x = params if k == 0 else gflops
            ax.plot(x, al, linestyle="none", marker=marker, markersize=7, markerfacecolor=color,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=4)
            ax.annotate(name, (x, al), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK,
                        fontweight="bold", va="top")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Parameters (millions)" if k == 0 else "GFLOPs at 256×256")
    ys = [r[5] for r in pub] + [o[3] for o in ours if o[3] is not None]
    axes[0].set_ylim(min(ys) - 0.35, max(ys) + 0.35)
    axes[0].set_xlim(0.5, 600)
    axes[1].set_xlim(0.5, 600)
    axes[0].set_ylabel("ISTD error, whole image (Lab)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(FIG, "efficiency.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIG, "efficiency.png"), dpi=200)
    plt.close(fig)
    print("wrote paper/figures/efficiency.pdf")


def _select_by_quantiles(errors, qs):
    order = np.argsort(errors)
    return [int(order[min(len(order) - 1, int(round(q * (len(order) - 1))))]) for q in qs]


def fig_qualitative_shadow():
    """Input | pix2pix (bicubic) | proposed (deployed, full res) | ground truth | predicted mask, for test
    images at the 10/35/60/85 % quantiles of the proposed model's error, plus its worst case."""
    p2p_dir = os.path.join(RES, "samples", "shadow_pix2pix", "bicubic")
    onnx = os.path.join(ROOT, "weights", "shadow_lite_L.onnx")
    if not (os.path.isdir(p2p_dir) and os.path.exists(onnx)):
        return
    from PIL import Image
    from skimage.color import rgb2lab

    from deshade.data import ISTDTest
    from deshade.inference import DeShade

    ds = ISTDTest()
    eng = DeShade(shadow_model=onnx)
    errs = []
    for i in range(len(ds)):
        A, B, C, name = ds[i]
        r = eng.remove_shadow(A)
        errs.append(float(np.abs(rgb2lab(r.image / 255.0) - rgb2lab(C / 255.0)).sum(axis=2).mean()))
    idx = _select_by_quantiles(np.array(errs), [0.10, 0.35, 0.60, 0.85, 1.0])
    plt = mpl()
    cols = ["Input", "pix2pix (thesis)", "Proposed", "Ground truth", "Predicted mask"]
    fig, axes = plt.subplots(len(idx), 5, figsize=(7.0, 1.08 * len(idx) + 0.25))
    for r, i in enumerate(idx):
        A, B, C, name = ds[i]
        res = eng.remove_shadow(A)
        p2p = np.asarray(Image.open(os.path.join(p2p_dir, os.path.splitext(name)[0] + ".png")).convert("RGB"))
        for c, im in enumerate([A, p2p, res.image, C, res.mask]):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=7.5, color=INK)
        axes[r, 0].set_ylabel("worst" if r == len(idx) - 1 else f"{errs[i]:.1f}", fontsize=6.5, color=INK2)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.94, bottom=0.005, wspace=0.03, hspace=0.04)
    fig.savefig(os.path.join(FIG, "qualitative_shadow.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIG, "qualitative_shadow.png"), dpi=150)
    plt.close(fig)
    write("qualitative_shadow_selection.tex", "% " + json.dumps(
        {"indices": idx, "errors": [errs[i] for i in idx], "names": [ds[i][3] for i in idx]}) + "\n")
    print("wrote paper/figures/qualitative_shadow.pdf")


def fig_qualitative_matte(n_pool=400, seed=0):
    """Input | alpha | composite on a new background | ground truth for DUTS-TE images at the
    10/35/60/85 % quantiles of the per-image MAE over a seeded random pool, plus the worst of the pool."""
    onnx = os.path.join(ROOT, "weights", "matte_lite_L.onnx")
    if not os.path.exists(onnx):
        return
    from deshade.data import DUTSTest
    from deshade.inference import DeShade, composite

    ds = DUTSTest()
    eng = DeShade(matte_model=onnx)
    rng = np.random.default_rng(seed)
    pool = rng.choice(len(ds), size=min(n_pool, len(ds)), replace=False)
    errs = []
    for i in pool:
        img, gt, _ = ds[int(i)]
        a = eng.matte(img).alpha
        errs.append(float(np.abs(a.astype(np.float32) - gt.astype(np.float32)).mean() / 255.0))
    sel = [int(pool[j]) for j in _select_by_quantiles(np.array(errs), [0.10, 0.35, 0.60, 0.85, 1.0])]
    plt = mpl()
    cols = ["Input", "Predicted alpha", "New background", "Ground truth"]
    fig, axes = plt.subplots(len(sel), 4, figsize=(5.6, 1.25 * len(sel) + 0.25))
    for r, i in enumerate(sel):
        img, gt, _ = ds[i]
        a = eng.matte(img).alpha
        comp = composite(img, a, mode="color", color="#3678c8")
        for c, im in enumerate([img, a, comp, gt]):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=7.5, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.005, wspace=0.03, hspace=0.04)
    fig.savefig(os.path.join(FIG, "qualitative_matte.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIG, "qualitative_matte.png"), dpi=150)
    plt.close(fig)
    print("wrote paper/figures/qualitative_matte.pdf")


def highlights(m):
    """Journal highlights (at most 85 characters each), from the generated numbers."""
    items = [
        "A lightweight GAN predicts relighting maps and alpha mattes instead of pixels",
        f"The generator is {m['ParamRatio']}x smaller and {m['MacRatio']}x cheaper than the pix2pix baseline",
        "Guided-filter decoupling gives full-resolution output at a fixed network cost",
        f"With the same CPU training budget, the ISTD error falls from {m['PixEqAll']} to {m['LiteAll']}",
        "An open-source web application runs the models on any CPU with ONNX Runtime",
    ]
    for it in items:
        assert len(it) <= 85, (len(it), it)
    with open(os.path.join(ROOT, "paper", "highlights.md"), "w") as fh:
        fh.write("# Highlights\n\n" + "".join(f"- {it}\n" for it in items))
    print("wrote paper/highlights.md")


def readme_results(cx, eq):
    """Markdown result tables, written into README.md between the results markers."""
    ident, lite, p2p = load("shadow_identity.json"), load("shadow_lite_L.json"), load("shadow_pix2pix.json")
    matte, bench = load("matte_lite_L.json"), load("benchmark.json")
    onnx_s, onnx_m = load("onnx_shadow_fp32.json"), load("onnx_matte_fp32.json")

    def srow(name, res, mode="protocol", meta=None, minutes=None):
        s_, ns, al, ps, ss = shadow_row(res, mode)
        tm = minutes if minutes is not None else get(meta, "train_minutes")
        it = get(meta, "iters")
        train = f"{fint(it)} it, {'≈' if minutes is not None else ''}{fint(tm)} min" if tm else ""
        return f"| {name} | {train} | {f(s_)} | {f(ns)} | {f(al)} | {f(ps)} | {f(ss, 3)} |"

    lines = [
        "**Shadow removal**, ISTD test set (540 images, 256×256 protocol). S, NS, All: Lab error in the shadow,",
        "non-shadow and whole image (lower is better). Both models were trained on the same CPU (2 threads) with the same",
        "budget: run side by side, the pix2pix iterations take as long as those of DeShade (see the paper, Section 4.1).",
        "",
        "| Model | Training | S ↓ | NS ↓ | All ↓ | PSNR ↑ | SSIM ↑ |",
        "|---|---|---|---|---|---|---|",
        srow("Input image (no processing)", ident),
        srow("pix2pix (thesis), same budget", p2p, meta=get(p2p, "meta"),
             minutes=baseline_minutes(get(p2p, "meta", "iters"))),
        srow("**DeShade**", lite, meta=get(lite, "meta")),
    ]
    pt = get(load("paired_shadow.json"), "settings", "protocol", "tests", "All")
    if pt:
        lines += [
            "",
            f"Image by image, DeShade has the lower whole-image error on {fint(pt['b_better'])} of the {fint(pt['n'])} "
            f"test images (two-sided Wilcoxon signed-rank test, p {'< 0.001' if pt['wilcoxon_p'] < 0.001 else '= %.3f' % pt['wilcoxon_p']}; "
            "`scripts/paired_test.py`).",
        ]
    lines += [
        "",
        "**Full resolution** (640×480): the thesis pipeline upsamples its 256×256 output; DeShade applies its maps",
        "to the original pixels.",
        "",
        "| Pipeline | Training | S ↓ | NS ↓ | All ↓ | PSNR ↑ | SSIM ↑ |",
        "|---|---|---|---|---|---|---|",
        srow("Input image (no processing)", ident, "decoupled"),
        srow("pix2pix (thesis) + bicubic upsampling", p2p, "bicubic", get(p2p, "meta"),
             minutes=baseline_minutes(get(p2p, "meta", "iters"))),
        srow("**DeShade**, deployed ONNX model", onnx_s, "fullres", get(lite, "meta")),
    ]
    mg = get(matte, "results", "guided")
    og = get(onnx_m, "results", "guided")
    lines += [
        "",
        "**Background removal**, DUTS-TE (5,019 images), matte upsampled to the original size.",
        "",
        "| Model | Size | max F ↑ | MAE ↓ | weighted F ↑ | S-measure ↑ |",
        "|---|---|---|---|---|---|",
        f"| DeShade (PyTorch) | {f(cx['lite_matte']['params_M'], 2)} M params | {f(get(mg, 'maxF'), 3)} | "
        f"{f(get(mg, 'MAE'), 3)} | {f(get(mg, 'wF'), 3)} | {f(get(mg, 'Sm'), 3)} |",
        f"| DeShade, deployed ONNX model | {f(get(onnx_m, 'bytes') / 2**20, 1) if onnx_m else '--'} MB | "
        f"{f(get(og, 'maxF'), 3)} | {f(get(og, 'MAE'), 3)} | {f(get(og, 'wF'), 3)} | {f(get(og, 'Sm'), 3)} |",
    ]
    e2e1 = get(bench, "latency", "1_threads", "end_to_end")
    e2e4 = get(bench, "latency", "4_threads", "end_to_end")
    if e2e1:
        def t(e, size, key):
            return fint(get(e, size, key, "median_ms"))
        cpu = get(bench, "machine", "cpu")
        lines += [
            "",
            f"**Speed**: time from photograph to full-resolution result, ONNX Runtime on {cpu} (median, ms).",
            "",
            "| Pipeline | 640×480, 1 thread | 640×480, 4 threads | 12 MP, 1 thread | 12 MP, 4 threads |",
            "|---|---|---|---|---|",
        ]
        for name, key in (("pix2pix (thesis) + bicubic", "thesis pix2pix@256 + bicubic"),
                          ("DeShade FP32", "proposed decoupled (fp32)"), ("DeShade INT8", "proposed decoupled (int8)")):
            lines.append(f"| {name} | {t(e2e1, '640x480', key)} | {t(e2e4, '640x480', key)} | "
                         f"{t(e2e1, '4000x3000 (12 MP)', key)} | {t(e2e4, '4000x3000 (12 MP)', key)} |")
        bd = get(e2e1, "4000x3000 (12 MP)", "proposed decoupled (fp32) breakdown")
        onnx_s8 = load("onnx_shadow_int8.json")
        if bd and onnx_s and onnx_s8:
            lines += [
                "",
                f"At 12 MP, {fint(100 * bd['upsample_ms'] / bd['total_ms'])} % of the DeShade time is spent applying "
                "the maps to the full-resolution pixels. The thesis pipeline is faster on large images because it only "
                "resizes its 256×256 output, which blurs it (SSIM "
                f"{f(shadow_row(p2p, 'bicubic')[4], 3)} against {f(shadow_row(onnx_s, 'fullres')[4], 3)} at 640×480, "
                f"table above). INT8 makes the model file {f(get(onnx_s, 'bytes') / get(onnx_s8, 'bytes'), 1)} times "
                "smaller but is not faster on this CPU, so the web application uses the FP32 models.",
            ]
    text = "\n".join(lines)
    path = os.path.join(ROOT, "README.md")
    readme = open(path).read()
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    if a in readme and b in readme:
        readme = readme[: readme.index(a) + len(a)] + "\n" + text + "\n" + readme[readme.index(b):]
        with open(path, "w") as fh:
            fh.write(readme)
        print("updated README.md results")


def main():
    os.makedirs(GEN, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    cx = complexity()
    m, eq = numbers(cx)
    highlights(m)
    table_main(cx, eq)
    table_sota(cx, eq)
    table_fullres(cx)
    table_matte(cx)
    table_ablation(cx)
    table_speed(cx)
    readme_results(cx, eq)
    fig_convergence()
    fig_efficiency(cx)
    if "--no-qualitative" not in sys.argv:
        fig_qualitative_shadow()
        fig_qualitative_matte()


if __name__ == "__main__":
    main()
