"""A 2D diffusion sampler driven by the exact (empirical) denoiser, run on a swiss roll."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def swiss_roll(n: int = 3000, noise: float = 0.02, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    return np.c_[t * np.cos(t), t * np.sin(t)] / 10 + rng.normal(0, noise, (n, 2))


def denoise(x: np.ndarray, data: np.ndarray, sigma: float) -> np.ndarray:
    """Optimal denoiser E[x0 | x_sigma] for the empirical data distribution: a softmax average."""
    logits = -((x[:, None] - data[None]) ** 2).sum(-1) / (2 * sigma**2)
    w = np.exp(logits - logits.max(1, keepdims=True))
    return (w / w.sum(1, keepdims=True)) @ data


def noise_schedule(steps: int, sigma_max: float, sigma_min: float) -> np.ndarray:
    return np.r_[np.geomspace(sigma_max, sigma_min, steps), 0.0]


def sample(data, n=2500, steps=150, sigma_max=1.2, sigma_min=0.005, seed=1):
    """Probability-flow ODE (DDIM-style) from pure noise to data. Returns every step and sigmas."""
    rng = np.random.default_rng(seed)
    sigmas = noise_schedule(steps, sigma_max, sigma_min)
    x = rng.normal(0, sigma_max, (n, 2))
    xs = [x]
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        x0 = denoise(x, data, s)
        x = x0 + (s_next / s) * (x - x0)
        xs.append(x)
    return np.array(xs), sigmas


def animate(xs: np.ndarray, sigmas: np.ndarray, hold: int = 45) -> FuncAnimation:
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.92])
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), aspect="equal", xticks=[], yticks=[])
    sc = ax.scatter(*xs[0].T, s=3, c=np.hypot(*xs[-1].T), cmap="cool", linewidths=0)
    title = ax.set_title("", loc="left")
    steps = len(xs) - 1

    def update(f):
        i = min(f, steps)
        sc.set_offsets(xs[i])
        title.set_text(f"reverse diffusion  |  step {i:3d}/{steps}  |  sigma = {sigmas[i]:.3f}")
        return [sc]

    return FuncAnimation(fig, update, frames=steps + 1 + hold)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        data = swiss_roll(n=200)
        xs, sigmas = sample(data, n=100, steps=10)
        return animate(xs, sigmas, hold=2)
    data = swiss_roll()
    return animate(*sample(data))
