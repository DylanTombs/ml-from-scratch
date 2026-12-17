import numpy as np

from mlscratch import kmeans


def test_assign_picks_nearest_centroid():
    X = np.array([[0.0, 0.0], [10.0, 10.0]])
    C = np.array([[9.0, 9.0], [1.0, 1.0]])
    assert kmeans.assign(X, C).tolist() == [1, 0]


def test_empty_cluster_keeps_centroid():
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    C = np.array([[0.5, 0.0], [100.0, 100.0]])
    new = kmeans.update_centroids(X, C, np.array([0, 0]))
    np.testing.assert_allclose(new[1], C[1])
    np.testing.assert_allclose(new[0], [0.5, 0.0])


def test_inertia_never_increases_within_a_restart():
    X = kmeans.blobs(k=4, n_per=60)
    history = kmeans.kmeans_runs(X, k=4, restarts=2, iters=6)
    assert len(history) == 12
    for r in range(2):
        values = [it.inertia for it in history if it.restart == r]
        assert all(b <= a + 1e-9 for a, b in zip(values, values[1:]))
