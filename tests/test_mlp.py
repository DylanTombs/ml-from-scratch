import numpy as np

from mlscratch import mlp


def test_spirals_shape_and_labels():
    X, y = mlp.spirals(n=50, classes=3)
    assert X.shape == (150, 2)
    assert np.bincount(y).tolist() == [50, 50, 50]


def test_forward_probabilities_sum_to_one():
    params = mlp.init_mlp((2, 8, 3))
    acts, probs = mlp.forward(params, np.random.default_rng(0).normal(size=(10, 2)))
    assert len(acts) == 3
    np.testing.assert_allclose(probs.sum(1), 1.0)


def test_backward_matches_finite_differences():
    X, y = mlp.spirals(n=5)
    params = mlp.init_mlp((2, 4, 3), seed=1)
    acts, probs = mlp.forward(params, X)
    grads = mlp.backward(params, acts, probs, y)
    W, b = params[0]
    h = 1e-6
    bumped = [(W.copy(), b), *params[1:]]
    bumped[0][0][0, 0] += h
    numeric = (mlp.cross_entropy(mlp.forward(bumped, X)[1], y)
               - mlp.cross_entropy(probs, y)) / h
    assert abs(numeric - grads[0][0][0, 0]) < 1e-4


def test_adam_update_does_not_mutate_inputs():
    params = mlp.init_mlp((2, 4, 3))
    before = [p.copy() for layer in params for p in layer]
    zeros = [tuple(np.zeros_like(p) for p in layer) for layer in params]
    grads = [tuple(np.ones_like(p) for p in layer) for layer in params]
    new, _, _ = mlp.adam_update(params, grads, zeros, zeros, 1, 0.01)
    after = [p for layer in params for p in layer]
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert not np.array_equal(new[0][0], params[0][0])


def test_training_reduces_loss():
    X, y = mlp.spirals(n=60)
    run = mlp.train_mlp(X, y, epochs=80, grid_n=10, sizes=(2, 16, 16, 3), every=20)
    assert run.losses[-1] < run.losses[0]
    assert len(run.snapshots) == 4
    assert run.snapshots[0].shape == (10, 10)
