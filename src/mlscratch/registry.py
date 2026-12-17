"""Every animation the package can render, keyed by its CLI name."""

from collections.abc import Callable
from dataclasses import dataclass

from matplotlib.animation import FuncAnimation

from . import diffusion, kmeans, mlp, optimisers, tsne


@dataclass(frozen=True)
class Simulation:
    name: str
    title: str
    description: str
    build: Callable[[bool], FuncAnimation]


SIMULATIONS: dict[str, Simulation] = {
    sim.name: sim
    for sim in (
        Simulation("mlp", "Neural network from scratch",
                   "A 2-64-64-3 MLP learns three interleaved spirals with backprop and Adam.",
                   mlp.build),
        Simulation("kmeans", "k-means clustering",
                   "Lloyd's algorithm from random starts, three restarts.", kmeans.build),
        Simulation("tsne", "t-SNE from scratch",
                   "Exact-gradient t-SNE embedding the 8x8 handwritten digits.", tsne.build),
        Simulation("diffusion", "Diffusion sampler",
                   "Reverse diffusion with the exact denoiser turns noise into a swiss roll.",
                   diffusion.build),
        Simulation("optimisers", "Optimiser race",
                   "SGD, momentum and Adam on the same non-convex loss surface.",
                   optimisers.build),
    )
}
