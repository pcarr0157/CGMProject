import numpy as np
import pytest

from glucoscope.distance import band_size, cid_dtw_matrix, cid_euclidean, complexity, dtw_symmetric2


def test_band_matches_r_rounding():
    assert band_size(30) == 3


def test_dtw_identity_and_symmetry():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=30), rng.normal(size=30)
    assert dtw_symmetric2(x, x, 3) == 0
    assert dtw_symmetric2(x, y, 3) == pytest.approx(dtw_symmetric2(y, x, 3))


def test_dtw_zero_band_is_twice_manhattan():
    # with no warping allowed, symmetric2 walks the diagonal: 2*sum|x-y| minus the first step
    x, y = np.array([0.0, 1, 2, 3]), np.array([1.0, 1, 1, 1])
    d = np.abs(x - y)
    assert dtw_symmetric2(x, y, 0) == pytest.approx(d[0] + 2 * d[1:].sum())


def test_dtw_forgives_a_small_shift():
    t = np.arange(30)
    a = np.exp(-((t - 12) ** 2) / 8)
    b = np.exp(-((t - 14) ** 2) / 8)
    euclid_like = dtw_symmetric2(a, b, 0)
    assert dtw_symmetric2(a, b, 3) < 0.25 * euclid_like


def test_cid_penalises_complexity_difference():
    t = np.linspace(0, 2 * np.pi, 30)
    smooth, wiggly = np.sin(t), np.sin(t) + 0.3 * np.sin(8 * t)
    assert complexity(wiggly)[0] > complexity(smooth)[0]
    plain = cid_dtw_matrix(np.vstack([smooth, wiggly]), use_cf=False)[0, 1]
    cid = cid_dtw_matrix(np.vstack([smooth, wiggly]))[0, 1]
    assert cid > plain
    assert cid_euclidean(smooth, smooth) == 0


def test_cross_matrix_matches_self_matrix():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(6, 30))
    full = cid_dtw_matrix(w)
    cross = cid_dtw_matrix(w[:2], w)
    np.testing.assert_allclose(cross, full[:2], rtol=1e-5)
