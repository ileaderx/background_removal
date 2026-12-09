"""Shared fixtures: tiny randomly initialised models exported to ONNX, so the
test-suite needs neither the datasets nor the trained weights."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _export(task, path):
    torch = pytest.importorskip("torch")
    import importlib.util

    from deshade.models import build_lite

    spec = importlib.util.spec_from_file_location("export_onnx", os.path.join(ROOT, "scripts", "export_onnx.py"))
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)

    torch.manual_seed(0)
    g = build_lite(task, "small", pretrained=False).eval()
    # random (non-zero) head so the maps are not trivially zero
    with torch.no_grad():
        g.head.weight.normal_(0, 0.05)
        g.head.bias.zero_()
    exp.export_fp32(g, path)  # the same exporter as for the released weights
    return g


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    pytest.importorskip("onnxruntime")
    d = tmp_path_factory.mktemp("models")
    paths = {}
    gens = {}
    for task in ("shadow", "matte"):
        p = str(d / f"{task}.onnx")
        gens[task] = _export(task, p)
        paths[task] = p
    return paths, gens


@pytest.fixture
def rgb():
    rng = np.random.default_rng(0)
    # smooth image with an edge, so guided filtering has structure to follow
    h, w = 120, 160
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(x / w), (y / h), ((x + y) % 40 < 20) * 0.6 + 0.2], -1)
    img = img + rng.normal(0, 0.02, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
