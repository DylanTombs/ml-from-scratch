"""Exact-gradient t-SNE (van der Maaten & Hinton, 2008) on the 8x8 handwritten digits."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


@dataclass(frozen=True)
class Snapshot:
    embedding: np.ndarray
    iteration: int
    kl: float


def load_digits_data(limit: int | None = None):
    """The 1,797 scikit-learn digits as (X, y), optionally the first ``limit`` of them."""
    from sklearn.datasets import load_digits

    digits = load_digits()
    X, y = digits.data.astype(float), digits.target
    return (X, y) if limit is None else (X[:limit], y[:limit])


def _row_entropy(d: np.ndarray, beta: float):
    p = np.exp(-(d - d.min()) * beta)
    s = p.sum()
    return np.log(s) + beta * (d - d.min()) @ p / s, p / s


def _row_probabilities(d: np.ndarray, target: float, tol: float) -> np.ndarray:
    """Binary-search the Gaussian precision so the row's entropy matches log(perplexity)."""
    lo, hi, beta = 0.0, np.inf, 1.0
    for _ in range(60):
        H, p = _row_entropy(d, beta)
        if abs(H - target) < tol:
            break
        if H > target:
            lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
        else:
            hi, beta = beta, (beta + lo) / 2
    return p


def joint_probabilities(X: np.ndarray, perplexity: float = 30.0, tol: float = 1e-4) -> np.ndarray:
    """Symmetric P with p_ij = (p_j|i + p_i|j) / 2n; zero diagonal, sums to 1."""
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    n, target = len(X), np.log(perplexity)
    rows = []
    for i in range(n):
        p = _row_probabilities(np.delete(D[i], i), target, tol)
        rows.append(np.insert(p, i, 0.0))
    P = np.array(rows)
    return (P + P.T) / (2 * n)


def student_t_affinities(Y: np.ndarray):
    """Low-dimensional affinities q_ij proportional to (1 + |y_i - y_j|^2)^-1."""
    num = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(-1))
    np.fill_diagonal(num, 0)
    return num, np.maximum(num / num.sum(), 1e-12)


def kl_gradient(P: np.ndarray, Y: np.ndarray, exaggeration: float = 1.0):
    """dKL/dY = 4 sum_j (p_ij - q_ij)(1 + |y_i - y_j|^2)^-1 (y_i - y_j)."""
    num, Q = student_t_affinities(Y)
    PQ = exaggeration * P - Q
    return 4 * ((PQ * num)[:, :, None] * (Y[:, None] - Y[None])).sum(1), Q


def tsne(X, iters=600, lr=200.0, exaggeration=12.0, exag_iters=200, record_every=2,
         perplexity=30.0, seed=0) -> list[Snapshot]:
    """Gradient descent with momentum and adaptive gains; records the embedding as it forms."""
    P = np.maximum(joint_probabilities(X, perplexity), 1e-12)
    Y = np.random.default_rng(seed).normal(0, 1e-4, (len(X), 2))
    vel, gains, snaps = np.zeros_like(Y), np.ones_like(Y), []
    for it in range(iters):
        grad, Q = kl_gradient(P, Y, exaggeration if it < exag_iters else 1.0)
        gains = np.where(np.sign(grad) != np.sign(vel), gains + 0.2, gains * 0.8).clip(0.01)
        vel = (0.5 if it < 250 else 0.8) * vel - lr * gains * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
        if it % record_every == 0:
            snaps.append(Snapshot(Y, it, float((P * np.log(P / Q)).sum())))
    return snaps


def animate(snaps: list[Snapshot], y: np.ndarray) -> FuncAnimation:
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    sc = ax.scatter(*snaps[0].embedding.T, c=y, cmap="tab10", s=7, alpha=0.9, linewidths=0)
    classes = np.unique(y)
    labels = [ax.text(0, 0, str(d), fontsize=24, color="w", ha="center", va="center",
                      weight="bold") for d in classes]
    head = fig.text(0.015, 0.975, "", color="w", va="top", fontsize=10)

    def update(f):
        s = snaps[f]
        sc.set_offsets(s.embedding)
        lim = np.percentile(np.abs(s.embedding), 99.5, axis=0) * 1.15 + 1e-3
        ax.set(xlim=(-lim[0], lim[0]), ylim=(-lim[1], lim[1]))
        for d, t in zip(classes, labels):
            t.set_position(np.median(s.embedding[y == d], 0))
        head.set_text(f"t-SNE from scratch  |  digits {len(y):,} x 64  |  "
                      f"iter {s.iteration:3d}  |  KL {s.kl:.3f}")
        return [sc]

    return FuncAnimation(fig, update, frames=len(snaps))


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        X, y = load_digits_data(limit=120)
        return animate(tsne(X, iters=20, exag_iters=10, record_every=5, perplexity=10.0), y)
    X, y = load_digits_data()
    return animate(tsne(X), y)
