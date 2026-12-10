import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deshade.data import phone_augment  # noqa: E402


def _batch(n=16, h=64, w=96):
    """Smooth pictures (JPEG and noise change them by a few grey levels, as with photos)."""
    g = torch.Generator().manual_seed(1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    base = 0.15 + 0.6 * torch.stack([xx, yy, (xx + yy) / 2])
    y = base[None] * (0.8 + 0.4 * torch.rand(n, 3, 1, 1, generator=g))
    m = (xx > 0.5).float().expand(n, 1, h, w).clone()
    return {"x": y.clone(), "y": y, "mask": m}


def test_shadow_target_follows_camera_changes():
    b = _batch()
    x0, m0 = b["x"].clone(), b["mask"].clone()
    out = phone_augment(b, "shadow", torch.Generator().manual_seed(0))
    x, y = out["x"], out["y"]
    assert x.shape == x0.shape and x.dtype == torch.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert torch.equal(out["mask"], m0)
    # some samples are changed, some are left as they are
    changed = (x - x0).abs().flatten(1).mean(1)
    assert (changed > 0.01).any() and (changed < 1e-6).any()
    # input and target saw the same exposure and colour cast: only noise and JPEG separate them
    gap = (x - y).abs().flatten(1).mean(1)
    assert float(gap.max()) < 0.05
    camera = (y - x0).abs().flatten(1).mean(1) > 1e-6
    assert camera.any() and not camera.all()


def test_matte_batch_has_no_target_to_change():
    b = _batch()
    del b["y"]
    m0 = b["mask"].clone()
    out = phone_augment(b, "matte", torch.Generator().manual_seed(0))
    assert set(out) == {"x", "mask"} and torch.equal(out["mask"], m0)


def test_same_generator_state_gives_the_same_batch():
    a = phone_augment(_batch(), "shadow", torch.Generator().manual_seed(5))
    b = phone_augment(_batch(), "shadow", torch.Generator().manual_seed(5))
    np.testing.assert_array_equal(a["x"].numpy(), b["x"].numpy())
