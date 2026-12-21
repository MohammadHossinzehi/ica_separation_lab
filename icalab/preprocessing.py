"""Centering and whitening.

Convention used throughout the package: data matrices are laid out as
(n_channels, n_samples), the way signal processing texts write x(t) = A s(t).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Whitener:
    """Result of whitening a centred data matrix.

    Attributes
    ----------
    mean : (n_channels,) channel means that were removed.
    K : (k, n_channels) whitening matrix, Z = K (X - mean).
    dewhiten : (n_channels, k) pseudo inverse of K, X - mean ~= dewhiten Z.
    eigenvalues : covariance eigenvalues in descending order (all of them).
    """

    mean: np.ndarray
    K: np.ndarray
    dewhiten: np.ndarray
    eigenvalues: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.K @ (X - self.mean[:, None])


def as_signal_matrix(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("expected a 2D array shaped (n_channels, n_samples)")
    if X.shape[0] > X.shape[1]:
        raise ValueError(
            f"got shape {X.shape}: more channels than samples; "
            "pass data as (n_channels, n_samples)"
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("data contains NaN or inf")
    return X


def whiten(X, n_components: int | None = None, method: str = "pca",
           rank_tol: float = 1e-10):
    """Centre and whiten X so that the result has identity covariance.

    method="pca" gives Z = D^-1/2 E^T x (components ordered by variance and
    optionally truncated); method="zca" additionally rotates back,
    Z = E D^-1/2 E^T x, which keeps each output close to its input channel.
    ZCA cannot reduce dimension, so n_components must be None for it.

    Returns (Z, Whitener).
    """
    X = as_signal_matrix(X)
    n, T = X.shape
    mean = X.mean(axis=1)
    Xc = X - mean[:, None]
    C = (Xc @ Xc.T) / T
    d, E = np.linalg.eigh(C)
    order = np.argsort(d)[::-1]
    d, E = d[order], E[:, order]

    rank = int(np.sum(d > rank_tol * max(d[0], np.finfo(float).tiny)))
    if rank == 0:
        raise ValueError("data has zero variance")
    k = rank if n_components is None else int(n_components)
    if not 1 <= k <= n:
        raise ValueError(f"n_components must be in [1, {n}]")
    if k > rank:
        raise ValueError(
            f"requested {k} components but the data only has rank {rank}"
        )

    if method == "pca":
        Ek, dk = E[:, :k], d[:k]
        K = (Ek / np.sqrt(dk)).T
        dewhiten = Ek * np.sqrt(dk)
    elif method == "zca":
        if n_components is not None and k != n:
            raise ValueError("ZCA whitening cannot reduce dimension")
        if rank < n:
            raise ValueError("ZCA whitening needs full rank data")
        K = (E / np.sqrt(d)) @ E.T
        dewhiten = (E * np.sqrt(d)) @ E.T
    else:
        raise ValueError(f"unknown whitening method {method!r}")

    Z = K @ Xc
    return Z, Whitener(mean=mean, K=K, dewhiten=dewhiten, eigenvalues=d)


def sym_decorrelation(W: np.ndarray) -> np.ndarray:
    """Return (W W^T)^-1/2 W, the orthogonal matrix closest to W."""
    s, u = np.linalg.eigh(W @ W.T)
    s = np.clip(s, np.finfo(float).tiny, None)
    return (u / np.sqrt(s)) @ u.T @ W


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    """Haar distributed random orthogonal matrix (QR with sign fix)."""
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))
