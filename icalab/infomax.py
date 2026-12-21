"""Extended Infomax (Bell and Sejnowski, 1995; Lee, Girolami and Sejnowski, 1999).

Natural gradient ascent of the likelihood of a model whose sources follow a
super Gaussian (sech^2 like) or sub Gaussian (bimodal) density. The rule

    dW = lr * (I - K tanh(U) U^T / b - U U^T / b) W,     K = diag(k_i)

uses k_i = +1 for super Gaussian and k_i = -1 for sub Gaussian sources. The
sign is re estimated from the data with the stability criterion

    k_i = sign(E[sech^2 u_i] E[u_i^2] - E[u_i tanh u_i]),

which is what lets the extended version separate mixtures of both kinds.
"""
from __future__ import annotations

import numpy as np

from .preprocessing import whiten
from .result import ICAResult, build_result


def kurtosis_signs(U) -> np.ndarray:
    t = np.tanh(U)
    sech2 = 1.0 - t * t
    crit = sech2.mean(axis=1) * (U * U).mean(axis=1) - (U * t).mean(axis=1)
    k = np.sign(crit)
    k[k == 0] = 1.0
    return k


def infomax(X, n_components=None, extended=True, learning_rate=None,
            block_size=None, max_epochs=1000, tol=1e-7, anneal=0.9,
            anneal_angle_deg=60.0, random_state=None,
            whiten_method="pca") -> ICAResult:
    """Run (extended) Infomax on X shaped (n_channels, n_samples).

    With extended=False every source is assumed super Gaussian, which is the
    original Bell Sejnowski algorithm; it fails on sub Gaussian sources and
    the tests show it.
    """
    Z, wh = whiten(X, n_components, method=whiten_method)
    k, T = Z.shape
    rng = np.random.default_rng(random_state)
    if block_size is None:
        block_size = int(np.clip(np.sqrt(T / 3.0), 16, T))
    lr0 = 0.01 / np.log(k * k + 1.0) if learning_rate is None else learning_rate
    lr = lr0
    I = np.eye(k)
    W = I.copy()
    signs = np.ones(k)
    prev_step = None
    converged = False
    restarts = 0
    epoch = 0
    while epoch < max_epochs:
        epoch += 1
        W_start = W.copy()
        if extended:
            signs = kurtosis_signs(W @ Z)
        perm = rng.permutation(T)
        blew_up = False
        for start in range(0, T - block_size + 1, block_size):
            idx = perm[start:start + block_size]
            U = W @ Z[:, idx]
            b = U.shape[1]
            grad = I - (signs[:, None] * np.tanh(U)) @ U.T / b - U @ U.T / b
            W = W + lr * grad @ W
            if not np.all(np.isfinite(W)) or np.max(np.abs(W)) > 1e6:
                blew_up = True
                break
        if blew_up:
            # Too large a step: restart from scratch with a smaller rate.
            restarts += 1
            if restarts > 20:
                raise RuntimeError("Infomax diverged repeatedly")
            lr0 *= 0.5
            lr = lr0
            W = I.copy()
            prev_step = None
            continue
        step = (W - W_start).ravel()
        change = float(step @ step)
        if prev_step is not None and change > 0:
            cosang = step @ prev_step / np.sqrt(change * (prev_step @ prev_step))
            angle = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
            if angle > anneal_angle_deg:
                lr *= anneal
        prev_step = step
        if change < tol:
            converged = True
            break
    # Normalise rows so every estimated source has unit variance.
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    return build_result(W, Z, wh, "infomax-extended" if extended else "infomax",
                        epoch, converged,
                        {"signs": signs, "learning_rate": lr,
                         "restarts": restarts})
