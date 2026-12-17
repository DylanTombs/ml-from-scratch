"""Lloyd's k-means from random initial centroids, with several restarts."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation


@dataclass(frozen=True)
class Iteration:
    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    restart: int
    step: int


def blobs(k: int = 6, n_per: int = 250, spread: float = 0.8, seed: int = 4) -> np.ndarray:
    """``k`` Gaussian blobs of ``n_per`` points around random centres."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (k, 2))
    return np.vstack([c + rng.normal(0, spread, (n_per, 2)) for c in centres])


def assign(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for every point."""
    return np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)


def inertia(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    """Sum of squared distances from each point to its centroid."""
    return float(((X - C[labels]) ** 2).sum())


def update_centroids(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean of each cluster; an empty cluster keeps its old centroid."""
    return np.array([X[labels == j].mean(0) if (labels == j).any() else C[j]
                     for j in range(len(C))])


def kmeans_runs(X: np.ndarray, k: int = 6, restarts: int = 3, iters: int = 8, seed: int = 4):
    """Run Lloyd's algorithm from ``restarts`` random starts; record every iteration."""
    rng = np.random.default_rng(seed)
    history = []
    for r in range(restarts):
        C = X[rng.choice(len(X), k, replace=False)]
        for i in range(iters):
            labels = assign(X, C)
            history.append(Iteration(C, labels, inertia(X, C, labels), r, i))
            C = update_centroids(X, C, labels)
    return history


def animate(X: np.ndarray, history: list[Iteration], tween: int = 10) -> FuncAnimation:
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.06)
    k = len(history[0].centroids)
    colours = cm.cool(np.linspace(0, 1, k))
    pts = ax.scatter(*X.T, s=6, alpha=0.75, c=colours[history[0].labels])
    cents = ax.scatter(*history[0].centroids.T, marker="X", s=220, c="white",
                       edgecolor="black", zorder=5)
    ax.grid(True)
    title = ax.set_title("", loc="left")

    def update(f):
        i, s = divmod(f, tween)
        cur = history[i]
        nxt = history[min(i + 1, len(history) - 1)]
        a = s / tween if nxt.restart == cur.restart else 0.0
        pts.set_color(colours[cur.labels])
        cents.set_offsets((1 - a) * cur.centroids + a * nxt.centroids)
        title.set_text(f"k-means  k={k}  |  restart {cur.restart + 1}  |  iter {cur.step + 1}  |  "
                       f"inertia {cur.inertia:,.1f}")
        return [pts, cents]

    return FuncAnimation(fig, update, frames=len(history) * tween)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        X = blobs(k=3, n_per=40)
        return animate(X, kmeans_runs(X, k=3, restarts=1, iters=3), tween=2)
    X = blobs()
    return animate(X, kmeans_runs(X))
