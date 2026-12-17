# ml-from-scratch

Machine learning algorithms written from scratch in NumPy, animated as they learn.

No autograd, no model libraries: every gradient, update rule and distance is written out by hand,
and each algorithm renders to an mp4 so you can watch it work.

| | |
|:---:|:---:|
| ![MLP learning spirals](docs/media/mlp.gif) | ![k-means](docs/media/kmeans.gif) |
| **Neural network from scratch** | **k-means clustering** |
| ![t-SNE on digits](docs/media/tsne.gif) | ![Diffusion sampler](docs/media/diffusion.gif) |
| **t-SNE from scratch** | **Diffusion sampler** |
| ![Optimiser race](docs/media/optimisers.gif) | |
| **Optimiser race** | |

## The algorithms

### Neural network from scratch (`mlp`)

A 2-64-64-3 multilayer perceptron learns to separate three interleaved spirals. The forward pass
is ReLU hidden layers into a softmax; the loss is mean cross-entropy. Backpropagation starts from
the softmax-cross-entropy gradient

$$\frac{\partial L}{\partial z} = \frac{1}{n}(p - y)$$

and pushes it back through each layer, masking by the ReLU derivative. Parameters are updated
with Adam, using bias-corrected first and second moments. The left panel shows the decision
regions over the plane as they form; the right panel shows loss and accuracy.

### k-means clustering (`kmeans`)

Lloyd's algorithm alternates two steps: assign each point to its nearest centroid, then move
each centroid to the mean of its points. Each step can only lower the inertia

$$J = \sum_i \lVert x_i - \mu_{c(i)} \rVert^2,$$

so the algorithm converges, but only to a local minimum. Three restarts from random centroids
show how much the result depends on the start.

### t-SNE from scratch (`tsne`)

Embeds the 1,797 8x8 handwritten digits (64 dimensions) into the plane. For each point a
Gaussian bandwidth is binary-searched so its neighbour distribution has the target perplexity;
these are symmetrised into joint probabilities $p_{ij}$. In the plane, similarities use a
Student-t kernel $q_{ij} \propto (1 + \lVert y_i - y_j \rVert^2)^{-1}$, and the embedding
follows the exact gradient of $\mathrm{KL}(P \parallel Q)$:

$$\frac{\partial C}{\partial y_i} = 4 \sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \lVert y_i - y_j \rVert^2)^{-1}$$

with early exaggeration, momentum and adaptive gains, as in van der Maaten and Hinton (2008).

### Diffusion sampler (`diffusion`)

A diffusion model without a neural network. For an empirical dataset the optimal denoiser has a
closed form: a softmax-weighted average of the data points,

$$D(x, \sigma) = \mathbb{E}[x_0 \mid x_\sigma = x] = \sum_i w_i(x, \sigma)\, x_0^{(i)}, \qquad w_i \propto \exp\left(-\frac{\lVert x - x_0^{(i)} \rVert^2}{2\sigma^2}\right).$$

Starting from Gaussian noise, the probability-flow ODE is stepped down a geometric noise schedule
(a DDIM-style update, $x \leftarrow D + \tfrac{\sigma'}{\sigma}(x - D)$), and the cloud of points
condenses onto a swiss roll.

### Optimiser race (`optimisers`)

SGD, heavy-ball momentum and Adam start from the same point on the same non-convex surface: two
peaks, a deep basin and a sinusoidal ripple. With the same learning rate, only momentum carries
enough speed through the ripple to reach the deep basin.

$$v \leftarrow \beta v + \nabla L, \qquad \theta \leftarrow \theta - \eta v$$

## Quickstart

Requires Python 3.10 or later.

```bash
uv venv && uv pip install -e ".[dev]"
source .venv/bin/activate

python -m mlscratch list              # what can be rendered
python -m mlscratch render all        # every animation, into media/
python -m mlscratch render tsne mlp   # just these
python -m mlscratch render all --fast # tiny sizes, a quick smoke test
```

The full set takes a couple of minutes; t-SNE on all 1,797 digits is the slowest.

Every algorithm is also a plain function you can import:

```python
from mlscratch import kmeans

X = kmeans.blobs(k=4)
history = kmeans.kmeans_runs(X, k=4)
print(history[-1].inertia)
```

## Tests

```bash
ruff check .
pytest --cov=mlscratch
```

The tests check the maths, not just that the code runs: backprop against finite differences,
k-means inertia never increasing, t-SNE's $P$ being symmetric and normalised, the denoiser's
limits at small and large $\sigma$, and each optimiser lowering the loss.

## Layout

```
src/mlscratch/
  mlp.py          spirals, forward/backward pass, Adam, training loop
  kmeans.py       Lloyd's algorithm with restarts
  tsne.py         perplexity search, KL gradient, optimisation
  diffusion.py    exact denoiser, noise schedule, sampler
  optimisers.py   loss surface, SGD / momentum / Adam
  registry.py     the animations the CLI knows about
  render.py       mp4 output via ffmpeg
  style.py        shared dark theme
  __main__.py     command line
tests/            one test file per module, plus the CLI
```

Each module keeps its numerics (pure functions on NumPy arrays) separate from its animation.

## License

MIT. See [LICENSE](LICENSE).
