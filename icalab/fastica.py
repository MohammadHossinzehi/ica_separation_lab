"""FastICA (Hyvarinen and Oja, 2000): fixed point negentropy maximisation.

Both estimation strategies are implemented:

* deflation: components are extracted one at a time with Gram Schmidt
  against the ones already found;
* symmetric (parallel): all rows are updated at once and then made
  orthogonal again with (W W^T)^-1/2 W, so no estimation error accumulates
  from earlier components.
"""
from __future__ import annotations

import numpy as np

from .preprocessing import random_orthogonal, sym_decorrelation, whiten
from .result import ICAResult, build_result


def _logcosh(u, alpha=1.0):
    t = np.tanh(alpha * u)
    return t, alpha * (1.0 - t * t)


def _exp(u, alpha=None):
    e = np.exp(-0.5 * u * u)
    return u * e, (1.0 - u * u) * e


def _cube(u, alpha=None):
    return u ** 3, 3.0 * u * u


NONLINEARITIES = {"logcosh": _logcosh, "exp": _exp, "cube": _cube}


def _get_fun(fun):
    if callable(fun):
        return fun
    try:
        return NONLINEARITIES[fun]
    except KeyError:
        raise ValueError(
            f"unknown nonlinearity {fun!r}; choose from {sorted(NONLINEARITIES)}"
        ) from None


def fastica_rotation_symmetric(Z, fun="logcosh", alpha=1.0, max_iter=500,
                               tol=1e-8, W0=None, rng=None):
    """Symmetric FastICA on whitened data Z (k, T). Returns (W, n_iter, ok)."""
    g = _get_fun(fun)
    k, T = Z.shape
    rng = np.random.default_rng(rng)
    W = sym_decorrelation(random_orthogonal(k, rng) if W0 is None
                          else np.asarray(W0, float))
    for it in range(1, max_iter + 1):
        U = W @ Z
        gu, dgu = g(U, alpha)
        W_new = (gu @ Z.T) / T - dgu.mean(axis=1)[:, None] * W
        W_new = sym_decorrelation(W_new)
        # Rows are unit vectors, so |<w_new, w_old>| = 1 means no change
        # up to sign, which is the natural fixed point for ICA.
        lim = np.max(np.abs(np.abs(np.einsum("ij,ij->i", W_new, W)) - 1.0))
        W = W_new
        if lim < tol:
            return W, it, True
    return W, max_iter, False


def fastica_rotation_deflation(Z, fun="logcosh", alpha=1.0, max_iter=500,
                               tol=1e-8, W0=None, rng=None):
    """Deflationary FastICA. Returns (W, per_component_iters, all_ok)."""
    g = _get_fun(fun)
    k, T = Z.shape
    rng = np.random.default_rng(rng)
    init = random_orthogonal(k, rng) if W0 is None else np.asarray(W0, float)
    W = np.zeros((k, k))
    iters, ok_all = [], True
    for p in range(k):
        w = init[p].copy()
        w -= W[:p].T @ (W[:p] @ w)
        w /= np.linalg.norm(w)
        ok = False
        for it in range(1, max_iter + 1):
            u = w @ Z
            gu, dgu = g(u, alpha)
            w_new = (Z @ gu) / T - dgu.mean() * w
            w_new -= W[:p].T @ (W[:p] @ w_new)
            w_new /= np.linalg.norm(w_new)
            lim = abs(abs(w_new @ w) - 1.0)
            w = w_new
            if lim < tol:
                ok = True
                break
        iters.append(it)
        ok_all &= ok
        W[p] = w
    return W, iters, ok_all


def fastica(X, n_components=None, algorithm="symmetric", fun="logcosh",
            alpha=1.0, max_iter=500, tol=1e-8, whiten_method="pca",
            W0=None, random_state=None) -> ICAResult:
    """Run FastICA on X shaped (n_channels, n_samples).

    fun is "logcosh" (robust default), "exp" (good for very super Gaussian
    sources) or "cube" (kurtosis based, fast but outlier sensitive), or a
    callable u -> (g(u), g'(u)) taking a second ignored argument.
    """
    Z, wh = whiten(X, n_components, method=whiten_method)
    if algorithm == "symmetric":
        W, n_iter, ok = fastica_rotation_symmetric(
            Z, fun, alpha, max_iter, tol, W0, random_state)
    elif algorithm == "deflation":
        W, n_iter, ok = fastica_rotation_deflation(
            Z, fun, alpha, max_iter, tol, W0, random_state)
    else:
        raise ValueError("algorithm must be 'symmetric' or 'deflation'")
    return build_result(W, Z, wh, f"fastica-{algorithm}", n_iter, ok,
                        {"fun": fun if isinstance(fun, str) else "custom"})
