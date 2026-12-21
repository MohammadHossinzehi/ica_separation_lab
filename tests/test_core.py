"""Tests for whitening, joint diagonalisation and the evaluation metrics."""
import numpy as np
import pytest

from icalab import (amari_index, excess_kurtosis, hungarian,
                    joint_diagonalize, match_sources, negentropy_logcosh,
                    off_diagonal_mass, whiten)
from icalab.jade import cumulant_tensor
from icalab.metrics import align_sources, brute_force_assignment
from icalab.preprocessing import random_orthogonal, sym_decorrelation
from icalab.sobi import lagged_covariance


rng = np.random.default_rng(1234)


# whitening ---------------------------------------------------------------

def test_pca_whitening_gives_identity_covariance():
    X = rng.standard_normal((4, 3000)) * [[1], [5], [0.1], [3]] + 7.0
    X = rng.standard_normal((4, 4)) @ X
    Z, wh = whiten(X)
    assert np.allclose(Z.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(Z @ Z.T / Z.shape[1], np.eye(4), atol=1e-10)
    assert np.allclose(wh.dewhiten @ Z + wh.mean[:, None], X, atol=1e-9)
    assert np.allclose(wh.transform(X), Z)


def test_pca_whitening_truncates_to_top_variance():
    S = rng.standard_normal((3, 4000))
    A = rng.standard_normal((6, 3))
    X = A @ S                       # rank 3 data in 6 channels
    Z, wh = whiten(X)               # rank detected automatically
    assert Z.shape == (3, 4000)
    assert np.allclose(Z @ Z.T / 4000, np.eye(3), atol=1e-10)
    with pytest.raises(ValueError, match="rank"):
        whiten(X, n_components=4)
    Z2, _ = whiten(X, n_components=2)
    assert Z2.shape == (2, 4000)


def test_zca_whitening_is_symmetric_and_stays_near_channels():
    X = rng.standard_normal((3, 5000))
    X[1] += 0.3 * X[0]
    Z, wh = whiten(X, method="zca")
    assert np.allclose(wh.K, wh.K.T)
    assert np.allclose(Z @ Z.T / Z.shape[1], np.eye(3), atol=1e-10)
    # ZCA is the whitening closest to identity, so each output tracks its input.
    assert np.all(np.diag(np.corrcoef(Z, X)[:3, 3:]) > 0.9)
    with pytest.raises(ValueError):
        whiten(X, n_components=2, method="zca")


def test_whiten_rejects_bad_input():
    with pytest.raises(ValueError):
        whiten(np.ones(10))
    with pytest.raises(ValueError, match="channels"):
        whiten(rng.standard_normal((50, 3)))
    with pytest.raises(ValueError, match="NaN"):
        whiten(np.array([[1.0, np.nan, 2.0, 3.0]]))
    with pytest.raises(ValueError, match="variance"):
        whiten(np.ones((2, 10)))


def test_sym_decorrelation_returns_nearest_orthogonal():
    W = rng.standard_normal((5, 5))
    Q = sym_decorrelation(W)
    assert np.allclose(Q @ Q.T, np.eye(5), atol=1e-10)
    # The nearest orthogonal matrix is the polar factor U V^T from the SVD.
    U, _, Vt = np.linalg.svd(W)
    assert np.allclose(Q, U @ Vt, atol=1e-10)


# joint diagonalisation ---------------------------------------------------

def _exactly_joint_diagonalisable(m, k, seed):
    r = np.random.default_rng(seed)
    Q = random_orthogonal(k, r)
    Ds = [np.diag(r.standard_normal(k)) for _ in range(m)]
    return Q, np.array([Q @ D @ Q.T for D in Ds]), Ds


@pytest.mark.parametrize("m,k", [(1, 2), (2, 3), (5, 5), (10, 8)])
def test_joint_diagonalize_recovers_exact_basis(m, k):
    Q, Ms, Ds = _exactly_joint_diagonalisable(m, k, seed=m * 10 + k)
    V, D, sweeps, ok = joint_diagonalize(Ms)
    assert ok
    assert np.allclose(V.T @ V, np.eye(k), atol=1e-10)
    assert off_diagonal_mass(D) < 1e-12 * max(1.0, np.sum(Ms ** 2))
    for Mi, Di in zip(Ms, D):
        assert np.allclose(V.T @ Mi @ V, Di, atol=1e-10)
    if m >= 2:
        # With two or more generic matrices the basis is unique up to
        # permutation and sign: |V^T Q| must be a permutation matrix.
        P = np.abs(V.T @ Q)
        assert np.allclose(np.sort(P, axis=1)[:, -1], 1.0, atol=1e-8)


def test_joint_diagonalize_single_matrix_matches_eigh():
    M = rng.standard_normal((6, 6))
    M = M + M.T
    V, D, _, _ = joint_diagonalize(M[None])
    assert np.allclose(np.sort(np.diag(D[0])), np.linalg.eigvalsh(M))


def test_jacobi_sweeps_never_increase_off_diagonal_mass():
    Ms = rng.standard_normal((6, 5, 5))
    Ms = Ms + Ms.transpose(0, 2, 1)       # not jointly diagonalisable
    V = np.eye(5)
    last = off_diagonal_mass(Ms)
    for _ in range(15):
        V, D, _, _ = joint_diagonalize(Ms, max_sweeps=1, V0=V)
        cur = off_diagonal_mass(D)
        assert cur <= last + 1e-9
        last = cur


# cumulants and lagged covariances ------------------------------------------

def test_cumulant_tensor_of_gaussian_is_near_zero_and_symmetric():
    Z = rng.standard_normal((3, 200000))
    Q = cumulant_tensor(Z)
    assert np.max(np.abs(Q)) < 0.06
    for perm in [(1, 0, 2, 3), (2, 1, 0, 3), (3, 2, 1, 0)]:
        assert np.allclose(Q, Q.transpose(perm))


def test_cumulant_tensor_diagonal_is_excess_kurtosis():
    Z = np.vstack([rng.uniform(-np.sqrt(3), np.sqrt(3), 100000),
                   rng.laplace(scale=1 / np.sqrt(2), size=100000)])
    Q = cumulant_tensor(Z)
    assert Q[0, 0, 0, 0] == pytest.approx(-1.2, abs=0.05)
    assert Q[1, 1, 1, 1] == pytest.approx(3.0, abs=0.4)


def test_lagged_covariance_matches_definition():
    Z = rng.standard_normal((2, 50))
    C = lagged_covariance(Z, 3)
    raw = sum(np.outer(Z[:, t], Z[:, t - 3]) for t in range(3, 50)) / 47
    assert np.allclose(C, 0.5 * (raw + raw.T))
    assert np.allclose(lagged_covariance(Z, 0), Z @ Z.T / 50)
    with pytest.raises(ValueError):
        lagged_covariance(Z, 50)


# metrics -----------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_hungarian_matches_brute_force(n):
    r = np.random.default_rng(n)
    for _ in range(40):
        C = r.integers(-20, 20, size=(n, n)).astype(float)
        p = hungarian(C)
        assert sorted(p) == list(range(n))
        best = brute_force_assignment(C)
        assert C[np.arange(n), p].sum() == C[np.arange(n), best].sum()


def test_hungarian_handles_ties_and_larger_inputs():
    assert sorted(hungarian(np.zeros((7, 7)))) == list(range(7))
    C = rng.standard_normal((30, 30))
    p = hungarian(C)
    # Optimality certificate: no pairwise swap can improve the assignment.
    base = C[np.arange(30), p].sum()
    for i in range(30):
        for j in range(i + 1, 30):
            q = p.copy()
            q[i], q[j] = q[j], q[i]
            assert C[np.arange(30), q].sum() >= base - 1e-12


def test_amari_index_properties():
    A = rng.standard_normal((4, 4))
    P = np.eye(4)[[2, 0, 3, 1]] * np.array([3.0, -0.5, 2.0, -7.0])[:, None]
    W = P @ np.linalg.inv(A)
    assert amari_index(W, A) == pytest.approx(0.0, abs=1e-12)
    assert amari_index(np.ones((3, 3)), np.eye(3)) == pytest.approx(1.0)
    noisy = W + 0.05 * rng.standard_normal((4, 4))
    val = amari_index(noisy, A)
    assert 0 < val < 1
    assert amari_index(5 * noisy, A) == pytest.approx(val)


def test_match_and_align_sources_undo_permutation_sign_and_scale():
    S = rng.standard_normal((4, 1000))
    perm = np.array([3, 1, 0, 2])
    signs = np.array([-1, 1, -1, 1])
    S_est = (S * [[2.0], [0.5], [3.0], [1.0]])[perm] * signs[:, None]
    p, s, c = match_sources(S_est, S)
    assert np.allclose(c, 1.0)
    for i in range(4):
        assert np.allclose(S_est[p[i]] * s[i] / np.std(S_est[p[i]]), S[i] / np.std(S[i]))
    assert np.allclose(align_sources(S_est, S), S)


def test_kurtosis_and_negentropy_reference_values():
    g = rng.standard_normal(400000)
    u = rng.uniform(size=400000)
    lap = rng.laplace(size=400000)
    k = excess_kurtosis(np.vstack([g, u, lap]))
    assert k == pytest.approx([0.0, -1.2, 3.0], abs=0.1)
    J = negentropy_logcosh(np.vstack([g, u, lap]))
    assert J[0] < 1e-5 and J[1] > 1e-4 and J[2] > 1e-4
