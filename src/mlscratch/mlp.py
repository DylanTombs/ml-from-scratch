"""A multilayer perceptron trained on three interleaved spirals with backprop and Adam."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

PALETTE = np.array(["#ff2d75", "#00e5ff", "#ffd400"])
REGIONS = ListedColormap(["#3a0a1f", "#04303a", "#3a3300"])
EXTENT = 1.25

Params = list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class TrainingRun:
    losses: np.ndarray
    accuracies: np.ndarray
    snapshots: list[np.ndarray]
    every: int


def spirals(n: int = 300, classes: int = 3, noise: float = 0.03, seed: int = 0):
    """``classes`` interleaved spiral arms of ``n`` points each, scaled to about [-1, 1]."""
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.random(n)) * 3 * np.pi
    arms = [
        np.c_[t * np.cos(t + k * 2 * np.pi / classes), t * np.sin(t + k * 2 * np.pi / classes)] / 9
        + rng.normal(0, noise, (n, 2))
        for k in range(classes)
    ]
    return np.vstack(arms), np.repeat(np.arange(classes), n)


def init_mlp(sizes=(2, 64, 64, 3), seed: int = 0) -> Params:
    """He-initialised weights and zero biases for each layer."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]


def forward(params: Params, X: np.ndarray):
    """ReLU hidden layers and a softmax output. Returns every activation and the probabilities."""
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(np.maximum(z, 0) if i < len(params) - 1 else z)
    logits = acts[-1] - acts[-1].max(1, keepdims=True)
    exp = np.exp(logits)
    return acts, exp / exp.sum(1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def backward(params: Params, acts: list[np.ndarray], probs: np.ndarray, y: np.ndarray) -> Params:
    """Gradients of the mean cross-entropy with respect to every weight and bias."""
    delta = (probs - np.eye(probs.shape[1])[y]) / len(y)
    grads = []
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((acts[i].T @ delta, delta.sum(0)))
        if i:
            delta = (delta @ W.T) * (acts[i] > 0)
    return grads[::-1]


def adam_update(params, grads, m, v, step, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step. Returns new (params, m, v) without touching the inputs."""
    m = [tuple(b1 * mi + (1 - b1) * gi for mi, gi in zip(ml, gl)) for ml, gl in zip(m, grads)]
    v = [tuple(b2 * vi + (1 - b2) * gi**2 for vi, gi in zip(vl, gl)) for vl, gl in zip(v, grads)]
    c1, c2 = 1 - b1**step, 1 - b2**step
    params = [
        tuple(p - lr * (mi / c1) / (np.sqrt(vi / c2) + eps) for p, mi, vi in zip(pl, ml, vl))
        for pl, ml, vl in zip(params, m, v)
    ]
    return params, m, v


def decision_grid(n: int) -> np.ndarray:
    g = np.linspace(-EXTENT, EXTENT, n)
    return np.c_[[a.ravel() for a in np.meshgrid(g, g)]].T


def train_mlp(X, y, epochs=600, lr=0.01, every=4, grid_n=200, sizes=(2, 64, 64, 3), seed=0):
    """Full-batch Adam on softmax cross-entropy, snapshotting the decision regions."""
    params = init_mlp(sizes, seed)
    m = [tuple(np.zeros_like(p) for p in layer) for layer in params]
    v = [tuple(np.zeros_like(p) for p in layer) for layer in params]
    grid = decision_grid(grid_n)
    losses, accs, snaps = [], [], []
    for epoch in range(1, epochs + 1):
        acts, probs = forward(params, X)
        losses.append(cross_entropy(probs, y))
        accs.append(float((probs.argmax(1) == y).mean()))
        params, m, v = adam_update(params, backward(params, acts, probs, y), m, v, epoch, lr)
        if epoch % every == 0:
            snaps.append(forward(params, grid)[1].argmax(1).reshape(grid_n, grid_n))
    return TrainingRun(np.array(losses), np.array(accs), snaps, every)


def animate(X, y, run: TrainingRun, sizes=(2, 64, 64, 3)) -> FuncAnimation:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.08, wspace=0.12)
    img = a1.imshow(run.snapshots[0], extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower",
                    cmap=REGIONS, vmin=0, vmax=2)
    a1.scatter(*X.T, c=PALETTE[y], s=7, edgecolor="none")
    title = a1.set_title("", loc="left")
    loss_line, = a2.plot([], [], color="#ff2d75", label="cross-entropy")
    acc_line, = a2.plot([], [], color="#00e5ff", label="accuracy")
    a2.set(xlim=(0, len(run.losses)), ylim=(1e-3, 3), yscale="log", xlabel="epoch")
    a2.grid(True)
    a2.legend(frameon=False, loc="lower left")
    arch = "-".join(map(str, sizes))

    def update(f):
        e = (f + 1) * run.every
        img.set_data(run.snapshots[f])
        loss_line.set_data(np.arange(e), run.losses[:e])
        acc_line.set_data(np.arange(e), run.accuracies[:e])
        title.set_text(f"MLP {arch} (ReLU, Adam)  |  epoch {e:4d}  |  "
                       f"loss {run.losses[e - 1]:.3f}  |  acc {run.accuracies[e - 1]:.3f}")
        return [img, loss_line, acc_line]

    return FuncAnimation(fig, update, frames=len(run.snapshots))


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        X, y = spirals(n=60)
        sizes = (2, 16, 16, 3)
        return animate(X, y, train_mlp(X, y, epochs=40, grid_n=40, sizes=sizes), sizes)
    X, y = spirals()
    return animate(X, y, train_mlp(X, y))
