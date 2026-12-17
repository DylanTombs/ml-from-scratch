import numpy as np
import pytest

from mlscratch import optimisers


def test_gradient_matches_analytic_ripple_free_point():
    g = optimisers.grad(0.2, -0.3)
    h = 1e-4
    gx = (optimisers.loss(0.2 + h, -0.3) - optimisers.loss(0.2 - h, -0.3)) / (2 * h)
    assert g[0] == pytest.approx(gx, rel=1e-4)


@pytest.mark.parametrize("name", list(optimisers.OPTIMISERS))
def test_each_optimiser_reduces_loss(name):
    trace = optimisers.run(optimisers.OPTIMISERS[name], iters=100)
    assert trace.shape == (101, 2)
    assert optimisers.loss(*trace[-1]) < optimisers.loss(*trace[0])


def test_momentum_reaches_the_deep_basin():
    traces = optimisers.race(iters=300)
    final = {k: optimisers.loss(*t[-1]) for k, t in traces.items()}
    assert final["Momentum"] < -0.5
    assert final["Momentum"] == min(final.values())


def test_steps_do_not_mutate_position():
    p = np.array([0.5, 0.5])
    optimisers.adam(p, np.ones(2), {})
    np.testing.assert_array_equal(p, [0.5, 0.5])
