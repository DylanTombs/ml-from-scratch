import numpy as np

from mlscratch import diffusion


def test_denoiser_returns_data_point_at_tiny_sigma():
    data = diffusion.swiss_roll(n=100)
    x = data[:5] + 1e-4
    np.testing.assert_allclose(diffusion.denoise(x, data, 1e-3), data[:5], atol=1e-3)


def test_denoiser_returns_mean_at_huge_sigma():
    data = diffusion.swiss_roll(n=100)
    out = diffusion.denoise(np.zeros((1, 2)), data, 1e6)
    np.testing.assert_allclose(out[0], data.mean(0), atol=1e-6)


def test_schedule_is_decreasing_and_ends_at_zero():
    s = diffusion.noise_schedule(10, 1.0, 0.01)
    assert len(s) == 11 and s[-1] == 0
    assert np.all(np.diff(s) < 0)


def test_samples_land_on_the_data():
    data = diffusion.swiss_roll(n=300)
    xs, sigmas = diffusion.sample(data, n=50, steps=40)
    assert xs.shape == (41, 50, 2)
    nearest = np.sqrt(((xs[-1][:, None] - data[None]) ** 2).sum(-1)).min(1)
    assert nearest.max() < 0.05
