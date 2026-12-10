import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from deshade.inference import DeShade, composite, encode_image, load_image, net_size_for


def test_net_size():
    assert net_size_for(480, 640, 256) == (192, 256)
    assert net_size_for(3000, 4000, 256) == (192, 256)
    assert net_size_for(4000, 3000, 256) == (256, 192)
    assert net_size_for(10, 10, 256) == (256, 256)
    h, w = net_size_for(1080, 1920, 256)
    assert h % 32 == 0 and w % 32 == 0


def test_shadow_engine_matches_torch(tiny_models, rgb):
    torch = pytest.importorskip("torch")
    paths, gens = tiny_models
    eng = DeShade(shadow_model=paths["shadow"], threads=1, workers=1)
    res = eng.remove_shadow(rgb)
    assert res.image.shape == rgb.shape and res.image.dtype == np.uint8
    assert res.mask.shape == rgb.shape[:2]
    assert res.timings["net_size"] == [192, 256]  # long side scaled to 256

    # same computation in PyTorch
    from deshade.guided_filter import fast_guided_upsample_torch, rgb_to_gray_torch
    from deshade.models import relight

    small = np.asarray(Image.fromarray(rgb).resize((256, 192), Image.BILINEAR))
    x_lr = torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        maps = gens["shadow"](x_lr)
        up = fast_guided_upsample_torch(rgb_to_gray_torch(x_lr), maps[:, :6], rgb_to_gray_torch(x))
        ref = (relight(x, up)[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    assert np.abs(res.image.astype(int) - ref.astype(int)).max() <= 2


def test_shadow_threads_and_bands_agree(tiny_models):
    paths, _ = tiny_models
    rng = np.random.default_rng(0)
    big = (rng.random((1100, 1000, 3)) * 255).astype(np.uint8)
    a = DeShade(shadow_model=paths["shadow"], threads=1, workers=1, band_rows=128).remove_shadow(big).image
    b = DeShade(shadow_model=paths["shadow"], threads=1, workers=3, band_rows=50).remove_shadow(big).image
    np.testing.assert_array_equal(a, b)


def test_matte_engine(tiny_models, rgb):
    paths, _ = tiny_models
    eng = DeShade(matte_model=paths["matte"], threads=1)
    res = eng.matte(rgb)
    assert res.alpha.shape == rgb.shape[:2] and res.alpha.dtype == np.uint8
    with pytest.raises(RuntimeError):
        eng.remove_shadow(rgb)


class _MirrorSensitiveSession:
    """Stands in for an ONNX session; its output depends on the left-right direction."""

    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, _outputs, feeds):
        return [np.cumsum(feeds["image"], axis=3)]


def test_flip_average_is_mirror_symmetric(rgb):
    """With mirror averaging, mirroring the photo mirrors the prediction."""
    sess = _MirrorSensitiveSession()
    mirrored = np.ascontiguousarray(rgb[:, ::-1])

    def asymmetry(eng):
        return np.abs(eng._predict(sess, rgb) - eng._predict(sess, mirrored)[..., ::-1]).max()

    assert asymmetry(DeShade()) > 1.0
    assert asymmetry(DeShade(flip=True)) < 1e-3


def test_flip_engine_runs(tiny_models, rgb):
    paths, _ = tiny_models
    eng = DeShade(shadow_model=paths["shadow"], matte_model=paths["matte"], threads=1, workers=1, flip=True)
    assert eng.info()["flip"] is True
    assert eng.remove_shadow(rgb).image.shape == rgb.shape
    assert eng.matte(rgb).alpha.shape == rgb.shape[:2]


def test_info_identifies_the_model_files(tiny_models):
    paths, _ = tiny_models
    info = DeShade(shadow_model=paths["shadow"], threads=1).info()
    assert info["matte"] is None
    with open(paths["shadow"], "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert info["shadow"]["sha256"] == digest[:16]


@pytest.mark.parametrize("mode", ["transparent", "alpha", "color", "blur", "black"])
def test_composite_modes(rgb, mode):
    alpha = np.zeros(rgb.shape[:2], np.uint8)
    alpha[30:90, 40:120] = 255
    out = composite(rgb, alpha, mode, color="#00ff00")
    if mode == "transparent":
        assert out.shape == rgb.shape[:2] + (4,)
        assert (out[..., 3] == alpha).all()
    elif mode == "alpha":
        assert out is alpha
    else:
        assert out.shape == rgb.shape
        # the opaque subject is unchanged
        np.testing.assert_array_equal(out[30:90, 40:120], rgb[30:90, 40:120])
    if mode == "color":
        assert tuple(out[0, 0]) == (0, 255, 0)
    if mode == "black":
        assert out[0, 0].sum() == 0


def test_composite_image_background(rgb):
    alpha = np.zeros(rgb.shape[:2], np.uint8)
    bg = np.full((50, 300, 3), 200, np.uint8)  # different aspect ratio: cover-fit
    out = composite(rgb, alpha, "image", background=bg)
    assert out.shape == rgb.shape and (out == 200).all()
    with pytest.raises(ValueError):
        composite(rgb, alpha, "image")
    with pytest.raises(ValueError):
        composite(rgb, alpha, "nope")


def test_load_image_orientation_and_alpha(tmp_path):
    im = Image.new("RGBA", (40, 20), (255, 0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    p = tmp_path / "a.png"
    im.save(p, exif=exif)
    arr = load_image(str(p))
    assert arr.shape == (40, 20, 3)  # rotated
    assert (arr == 255).all()  # transparent pixels flattened on white
    big = load_image(encode_image(np.zeros((100, 200, 3), np.uint8), "jpeg"), max_pixels=5000)
    assert big.shape[0] * big.shape[1] <= 5000


@pytest.mark.parametrize("fmt", ["png", "jpeg", "webp"])
def test_encode(fmt):
    data = encode_image(np.zeros((8, 8, 3), np.uint8), fmt)
    assert Image.open(io.BytesIO(data)).size == (8, 8)
