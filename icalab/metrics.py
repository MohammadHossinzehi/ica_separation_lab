"""Evaluation of separation quality.

ICA can only recover sources up to permutation, sign and scale, so every
metric here is invariant to those three ambiguities.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np


def hungarian(cost) -> np.ndarray:
    """Minimum cost perfect assignment for a square cost matrix.

    O(n^3) Kuhn Munkres with row and column potentials (the shortest
    augmenting path formulation). Returns perm with perm[i] = column
    assigned to row i.
    """
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("cost must be a square matrix")
    if not np.all(np.isfinite(C)):
        raise ValueError("cost must be finite")
    n = C.shape[0]
    INF = np.inf
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    match = np.zeros(n + 1, dtype=int)   # match[j] = row (1 based) on column j
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            delta, j1 = INF, 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while True:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
            if j0 == 0:
                break
    perm = np.empty(n, dtype=int)
    for j in range(1, n + 1):
        perm[match[j] - 1] = j - 1
    return perm


def brute_force_assignment(cost) -> np.ndarray:
    """Exhaustive oracle for hungarian(); only for tiny matrices."""
    C = np.asarray(cost, dtype=float)
    n = C.shape[0]
    best, best_p = np.inf, None
    for p in permutations(range(n)):
        c = sum(C[i, p[i]] for i in range(n))
        if c < best:
            best, best_p = c, p
    return np.array(best_p)


def amari_index(W, A) -> float:
    """Normalised Amari performance index of P = W A, in [0, 1].

    It is 0 exactly when P is a scaled permutation matrix (perfect
    separation) and grows as cross talk between sources increases.
    """
    P = np.abs(np.asarray(W, float) @ np.asarray(A, float))
    n = P.shape[0]
    if P.shape != (n, n):
        raise ValueError("W A must be square")
    if n == 1:
        return 0.0
    rows = (P / P.max(axis=1, keepdims=True)).sum(axis=1) - 1.0
    cols = (P / P.max(axis=0, keepdims=True)).sum(axis=0) - 1.0
    return float((rows.sum() + cols.sum()) / (2.0 * n * (n - 1)))


def correlation_matrix(S_est, S_true) -> np.ndarray:
    a = np.asarray(S_est, float)
    b = np.asarray(S_true, float)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def match_sources(S_est, S_true):
    """Optimally pair estimated with true sources.

    Returns (perm, signs, abs_corr): estimate perm[i] matches true source i,
    signs[i] is the sign that aligns it, abs_corr[i] the |correlation|.
    """
    R = correlation_matrix(S_est, S_true)          # (n_est, n_true)
    if R.shape[0] != R.shape[1]:
        raise ValueError("need as many estimated as true sources")
    col_for_row = hungarian(-np.abs(R))
    perm = np.empty_like(col_for_row)
    perm[col_for_row] = np.arange(len(col_for_row))
    picked = R[perm, np.arange(R.shape[1])]
    return perm, np.sign(picked), np.abs(picked)


def align_sources(S_est, S_true) -> np.ndarray:
    """Permute, flip and rescale S_est to best match S_true row by row."""
    perm, signs, _ = match_sources(S_est, S_true)
    S = np.asarray(S_est, float)[perm] * signs[:, None]
    scale = np.std(S_true, axis=1) / np.std(S, axis=1)
    return S * scale[:, None]


def excess_kurtosis(S) -> np.ndarray:
    S = np.asarray(S, float)
    S = S - S.mean(axis=-1, keepdims=True)
    m2 = np.mean(S * S, axis=-1)
    return np.mean(S ** 4, axis=-1) / (m2 * m2) - 3.0


def negentropy_logcosh(S) -> np.ndarray:
    """Hyvarinen's approximation J(y) ~ (E G(y) - E G(nu))^2 with G = log cosh.

    E log cosh(nu) for standard normal nu is the constant 0.3745672075...
    """
    S = np.asarray(S, float)
    S = (S - S.mean(axis=-1, keepdims=True)) / S.std(axis=-1, keepdims=True)
    G = np.mean(np.logaddexp(S, -S) - np.log(2.0), axis=-1)
    return (G - 0.3745672075) ** 2
