import numpy as np

from mlscratch import tsne


def test_joint_probabilities_are_symmetric_and_normalised():
    X = np.random.default_rng(0).normal(size=(30, 5))
    P = tsne.joint_probabilities(X, perplexity=5.0)
    np.testing.assert_allclose(P, P.T)
    assert np.isclose(P.sum(), 1.0)
    assert np.all(np.diag(P) == 0)


def test_row_probabilities_hit_target_perplexity():
    d = np.random.default_rng(1).random(40) * 10
    target = np.log(8.0)
    p = tsne._row_probabilities(d, target, 1e-5)
    entropy = -(p[p > 0] * np.log(p[p > 0])).sum()
    assert abs(entropy - target) < 1e-3


def test_kl_falls_and_clusters_separate():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 0.1, (20, 4)), rng.normal(5, 0.1, (20, 4))])
    snaps = tsne.tsne(X, iters=150, lr=10.0, exag_iters=50, record_every=10, perplexity=8.0)
    assert snaps[-1].kl < snaps[0].kl / 2
    Y = snaps[-1].embedding
    D = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    cluster = np.repeat([0, 1], 20)
    assert np.all(cluster[D.argmin(1)] == cluster)


def test_load_digits_limit():
    X, y = tsne.load_digits_data(limit=50)
    assert X.shape == (50, 64)
    assert y.shape == (50,)
