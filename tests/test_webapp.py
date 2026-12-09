import importlib
import io
import json

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def client(tiny_models, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    paths, _ = tiny_models
    monkeypatch.setenv("DESHADE_SHADOW_MODEL", paths["shadow"])
    monkeypatch.setenv("DESHADE_MATTE_MODEL", paths["matte"])
    monkeypatch.setenv("DESHADE_THREADS", "1")
    monkeypatch.setenv("DESHADE_MAX_PIXELS", "40000")
    monkeypatch.setenv("DESHADE_MAX_UPLOAD_MB", "1")
    import webapp.app as appmod

    appmod = importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        yield c


def _jpeg(w=160, h=120):
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    Image.fromarray((rng.random((h, w, 3)) * 255).astype(np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def test_index_and_health(client):
    assert "DeShade" in client.get("/").text
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["models"]["shadow"] and h["models"]["matte"]


def test_shadow(client):
    r = client.post("/api/shadow", files={"image": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).size == (160, 120)
    timing = json.loads(r.headers["x-deshade-timing"])
    assert timing["net_size"] == [192, 256] and "network_ms" in timing
    m = client.post("/api/shadow", files={"image": ("a.jpg", _jpeg(), "image/jpeg")}, data={"output": "mask"})
    assert Image.open(io.BytesIO(m.content)).mode == "L"


def test_background_modes(client):
    img = _jpeg()
    for mode, fmt, pil_mode in [("transparent", "png", "RGBA"), ("alpha", "png", "L"), ("color", "jpeg", "RGB"),
                                ("blur", "webp", "RGB"), ("black", "png", "RGB")]:
        r = client.post("/api/background", files={"image": ("a.jpg", img, "image/jpeg")}, data={"mode": mode, "format": fmt})
        assert r.status_code == 200, (mode, r.text)
        assert Image.open(io.BytesIO(r.content)).mode == pil_mode
    r = client.post("/api/background", files={"image": ("a.jpg", img, "image/jpeg"), "background": ("b.jpg", _jpeg(50, 90), "image/jpeg")},
                    data={"mode": "image"})
    assert r.status_code == 200


def test_errors(client):
    img = _jpeg()
    assert client.post("/api/background", files={"image": ("a.jpg", img, "image/jpeg")}, data={"mode": "x"}).status_code == 400
    assert client.post("/api/background", files={"image": ("a.jpg", img, "image/jpeg")},
                       data={"mode": "transparent", "format": "jpeg"}).status_code == 400
    assert client.post("/api/background", files={"image": ("a.jpg", img, "image/jpeg")}, data={"mode": "image"}).status_code == 400
    assert client.post("/api/shadow", files={"image": ("a.txt", b"not an image", "text/plain")}).status_code == 415
    assert client.post("/api/shadow", files={"image": ("a.jpg", b"", "image/jpeg")}).status_code == 400
    assert client.post("/api/shadow", files={"image": ("a.jpg", b"0" * (1024 * 1024 + 10), "image/jpeg")}).status_code == 413
    assert client.post("/api/shadow", files={"image": ("a.jpg", img, "image/jpeg")}, data={"format": "gif"}).status_code == 400


def test_downscale(client):
    r = client.post("/api/shadow", files={"image": ("a.jpg", _jpeg(400, 300), "image/jpeg")})
    assert r.headers["x-deshade-downscaled"] == "1"
    w, h = Image.open(io.BytesIO(r.content)).size
    assert w * h <= 40000
