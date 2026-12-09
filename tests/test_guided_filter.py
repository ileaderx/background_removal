import numpy as np
import pytest

from deshade.guided_filter import (
    GuidedUpsampler,
    _resize_bilinear_np,
    fast_guided_upsample_np,
    rgb_to_gray_np,
)


@pytest.mark.parametrize("h,w,H,W", [(48, 64, 120, 160), (16, 16, 75, 41), (32, 32, 32, 32), (5, 7, 20, 30)])
def test_numpy_matches_torch(h, w, H, W):
    torch = pytest.importorskip("torch")
    from deshade.guided_filter import fast_guided_upsample_torch

    rng = np.random.default_rng(1)
    g_lr = rng.random((h, w)).astype(np.float32)
    s_lr = rng.standard_normal((h, w, 3)).astype(np.float32)
    g_hr = rng.random((H, W)).astype(np.float32)
    a = fast_guided_upsample_np(g_lr, s_lr, g_hr)
    b = fast_guided_upsample_torch(
        torch.from_numpy(g_lr)[None, None], torch.from_numpy(s_lr).permute(2, 0, 1)[None], torch.from_numpy(g_hr)[None, None]
    )[0].permute(1, 2, 0).numpy()
    assert a.shape == (H, W, 3)
    assert np.abs(a - b).max() < 1e-4


def test_resize_matches_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    x = np.random.default_rng(2).random((9, 13, 2)).astype(np.float32)
    a = _resize_bilinear_np(x, 31, 17)
    b = F.interpolate(torch.from_numpy(x).permute(2, 0, 1)[None], size=(31, 17), mode="bilinear", align_corners=False)
    assert np.abs(a - b[0].permute(1, 2, 0).numpy()).max() < 1e-5


def test_bands_equal_whole():
    rng = np.random.default_rng(3)
    g_lr, s_lr = rng.random((24, 32)).astype(np.float32), rng.random((24, 32, 2)).astype(np.float32)
    g_hr = rng.random((100, 130)).astype(np.float32)
    up = GuidedUpsampler(g_lr, s_lr, 100, 130)
    whole = up.rows(g_hr, 0, 100)
    bands = np.concatenate([up.rows(g_hr[s : s + 7], s, min(100, s + 7)) for s in range(0, 100, 7)])
    np.testing.assert_allclose(whole, bands, atol=1e-6)


def test_constant_map_is_preserved():
    """A constant map must stay constant whatever the guide (a = 0, b = c)."""
    rng = np.random.default_rng(4)
    out = fast_guided_upsample_np(rng.random((20, 20)), np.full((20, 20, 1), 0.37), rng.random((80, 80)))
    np.testing.assert_allclose(out, 0.37, atol=1e-5)


def test_edges_follow_the_guide():
    """A map that equals the low-resolution guide is reproduced at high resolution."""
    H = W = 64
    yy, xx = np.mgrid[0:H, 0:W]
    guide_hr = ((xx > 30) * 0.8 + 0.1).astype(np.float32)
    guide_lr = guide_hr[::4, ::4]
    out = fast_guided_upsample_np(guide_lr, guide_lr[..., None], guide_hr, radius=2, eps=1e-6)[..., 0]
    assert np.abs(out - guide_hr).mean() < 0.02


def test_gray():
    img = np.ones((2, 2, 3), np.float32)
    np.testing.assert_allclose(rgb_to_gray_np(img), 1.0, atol=1e-6)
