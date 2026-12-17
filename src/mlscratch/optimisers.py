"""SGD, momentum and Adam racing down the same non-convex 2D loss surface."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation

from .style import hide_3d_panes

COLOURS = {"SGD": "#00e5ff", "Momentum": "#7CFC00", "Adam": "white"}
START = (-1.0, 1.0)

Step = Callable[[np.ndarray, np.ndarray, dict], tuple[np.ndarray, dict]]


def loss(x, y):
    """Two peaks, a deep basin and a ripple that traps optimisers without momentum."""
    return (1.6 * np.exp(-((x - 1) ** 2 + (y + 0.5) ** 2))
            + 1.1 * np.exp(-((x + 1.4) ** 2 + (y - 1.2) ** 2) / 0.6)
            - 0.9 * np.exp(-((x + 0.3) ** 2 + (y + 1.6) ** 2) / 0.5)
            + 0.15 * np.sin(2.2 * x) * np.cos(1.8 * y))


def grad(x, y, h: float = 1e-5) -> np.ndarray:
    """Central finite differences of the loss."""
    gx = (loss(x + h, y) - loss(x - h, y)) / (2 * h)
    gy = (loss(x, y + h) - loss(x, y - h)) / (2 * h)
    return np.array([gx, gy])


def sgd(p, g, state, lr=0.03, noise=0.02, seed=0):
    """Plain gradient descent with a little Gaussian noise standing in for minibatch noise."""
    rng = state.get("rng") or np.random.default_rng(seed)
    return p - lr * (g + noise * rng.standard_normal(2)), {"rng": rng}


def momentum(p, g, state, lr=0.03, beta=0.9):
    """Heavy-ball momentum: v <- beta v + g, p <- p - lr v."""
    v = beta * state.get("v", 0) + g
    return p - lr * v, {"v": v}


def adam(p, g, state, lr=0.03, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with bias-corrected first and second moments."""
    t = state.get("t", 0) + 1
    m = b1 * state.get("m", 0) + (1 - b1) * g
    v = b2 * state.get("v", 0) + (1 - b2) * g**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return p - lr * m_hat / (np.sqrt(v_hat) + eps), {"t": t, "m": m, "v": v}


OPTIMISERS: dict[str, Step] = {"SGD": sgd, "Momentum": momentum, "Adam": adam}


def run(step_fn: Step, start=START, iters: int = 300) -> np.ndarray:
    """Positions visited by ``step_fn`` from ``start``, shape (iters + 1, 2)."""
    p, state = np.array(start, float), {}
    trace = [p]
    for _ in range(iters):
        p, state = step_fn(p, grad(*p), state)
        trace.append(p)
    return np.array(trace)


def race(iters: int = 300) -> dict[str, np.ndarray]:
    return {name: run(fn, iters=iters) for name, fn in OPTIMISERS.items()}


def animate(traces, frames: int = 240, trail: int = 40, grid_n: int = 110) -> FuncAnimation:
    x = np.linspace(-3, 3, grid_n)
    X, Y = np.meshgrid(x, x)
    Z = loss(X, Y)
    fig = plt.figure(figsize=(12, 8))
    fig.subplots_adjust(0, 0, 1, 1)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    hide_3d_panes(ax)
    ax.contour(X, Y, Z, 14, zdir="z", offset=-1.4, cmap=cm.plasma, alpha=0.5, zorder=0)
    ax.plot_surface(X, Y, Z, cmap=cm.plasma, linewidth=0, rstride=1, cstride=1)
    ax.set_zlim(-1.4, 2)
    paths, heads = {}, {}
    for name in traces:
        paths[name], = ax.plot([], [], [], color=COLOURS[name], lw=2.5, label=name, zorder=10)
        heads[name], = ax.plot([], [], [], "o", color=COLOURS[name], ms=7, zorder=11)
    ax.legend(loc="upper left", frameon=False)
    length = len(next(iter(traces.values())))

    def update(f):
        ax.view_init(elev=30 + 6 * np.sin(2 * np.pi * f / frames), azim=-60 + 360 * f / frames)
        i = int(f / frames * length) + 1
        for name, t in traces.items():
            seg = t[max(0, i - trail):i]
            z = loss(seg[:, 0], seg[:, 1]) + 0.04
            paths[name].set_data_3d(seg[:, 0], seg[:, 1], z)
            heads[name].set_data_3d(seg[-1:, 0], seg[-1:, 1], z[-1:])
        return list(paths.values())

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(race(iters=20), frames=6, trail=5, grid_n=20)
    return animate(race())
