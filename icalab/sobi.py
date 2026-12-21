"""Second order separation for temporally structured sources.

AMUSE (Tong et al., 1991) diagonalises one symmetrised lagged covariance.
SOBI (Belouchrani et al., 1997) jointly diagonalises many of them, which
removes AMUSE's sensitivity to the choice of lag. Neither uses higher order
statistics, so they can separate Gaussian sources as long as their
autocorrelation functions differ, which FastICA, JADE and Infomax cannot.
"""
from __future__ import annotations

import numpy as np

from .jointdiag import joint_diagonalize
from .preprocessing import whiten
from .result import ICAResult, build_result


def lagged_covariance(Z, tau: int) -> np.ndarray:
    """Symmetrised lag tau covariance of zero mean data Z (k, T)."""
    k, T = Z.shape
    tau = int(tau)
    if not 0 <= tau < T:
        raise ValueError("lag must be in [0, n_samples)")
    if tau == 0:
        C = Z @ Z.T / T
    else:
        C = Z[:, tau:] @ Z[:, :-tau].T / (T - tau)
    return 0.5 * (C + C.T)


def amuse(X, n_components=None, tau=1, whiten_method="pca") -> ICAResult:
    """AMUSE: rotate by the eigenvectors of one lagged covariance."""
    Z, wh = whiten(X, n_components, method=whiten_method)
    C = lagged_covariance(Z, tau)
    d, V = np.linalg.eigh(C)
    order = np.argsort(d)[::-1]
    V = V[:, order]
    gaps = np.diff(d[order])
    return build_result(V.T, Z, wh, "amuse", 1, True,
                        {"tau": tau, "eigenvalues": d[order],
                         "min_eigengap": float(np.min(np.abs(gaps)))
                         if gaps.size else np.inf})


def sobi(X, n_components=None, lags=None, eps=1e-10, max_sweeps=200,
         whiten_method="pca") -> ICAResult:
    """SOBI with lags 1..100 by default (the value Belouchrani et al. use)."""
    Z, wh = whiten(X, n_components, method=whiten_method)
    T = Z.shape[1]
    if lags is None:
        lags = range(1, min(101, T // 2))
    lags = [int(t) for t in lags]
    if not lags or min(lags) < 1:
        raise ValueError("lags must be positive integers")
    mats = np.array([lagged_covariance(Z, t) for t in lags])
    V, _, sweeps, ok = joint_diagonalize(mats, eps=eps, max_sweeps=max_sweeps)
    return build_result(V.T, Z, wh, "sobi", sweeps, ok, {"lags": lags})
