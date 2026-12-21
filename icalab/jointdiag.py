"""Approximate joint diagonalisation of real symmetric matrices.

Implements the Jacobi angle method of Cardoso and Souloumiac (1996). Given
matrices M_1..M_m it finds an orthogonal V that minimises the summed squared
off diagonal mass of V^T M_i V. Each Givens rotation has a closed form
optimal angle, so every step is guaranteed not to increase the criterion.
JADE and SOBI both reduce to this routine.
"""
from __future__ import annotations

import numpy as np


def off_diagonal_mass(Ms) -> float:
    """Sum over matrices of the squared Frobenius norm of the off diagonal."""
    Ms = np.asarray(Ms, dtype=float)
    diag = np.einsum("mii->mi", Ms)
    return float(np.sum(Ms * Ms) - np.sum(diag * diag))


def joint_diagonalize(Ms, eps=1e-12, max_sweeps=200, V0=None):
    """Jointly diagonalise a stack of real symmetric matrices.

    Parameters
    ----------
    Ms : array (m, k, k) or sequence of (k, k) matrices, assumed symmetric.
    eps : a rotation is applied only if |sin(theta)| exceeds eps; a sweep in
        which no rotation fires ends the loop.
    V0 : optional orthogonal starting point.

    Returns
    -------
    V : (k, k) orthogonal matrix with V^T M_i V as diagonal as possible.
    D : (m, k, k) the rotated matrices V^T M_i V.
    sweeps : number of full sweeps over all index pairs.
    converged : True if the last sweep applied no rotation.
    """
    M = np.array(Ms, dtype=float, copy=True)
    if M.ndim == 2:
        M = M[None]
    if M.ndim != 3 or M.shape[1] != M.shape[2]:
        raise ValueError("expected a stack of square matrices (m, k, k)")
    M = 0.5 * (M + M.transpose(0, 2, 1))
    k = M.shape[1]
    V = np.eye(k) if V0 is None else np.array(V0, dtype=float, copy=True)
    if V0 is not None:
        M = np.einsum("ji,mjl,lk->mik", V, M, V)

    for sweep in range(1, max_sweeps + 1):
        rotated = False
        for p in range(k - 1):
            for q in range(p + 1, k):
                g1 = M[:, p, p] - M[:, q, q]
                g2 = M[:, p, q] + M[:, q, p]
                ton = g1 @ g1 - g2 @ g2
                toff = 2.0 * (g1 @ g2)
                theta = 0.5 * np.arctan2(toff, ton + np.hypot(ton, toff))
                c, s = np.cos(theta), np.sin(theta)
                if abs(s) <= eps:
                    continue
                rotated = True
                # Columns: M <- M J, then rows: M <- J^T M, with
                # J = [[c, -s], [s, c]] on the (p, q) block.
                Mp, Mq = M[:, :, p].copy(), M[:, :, q].copy()
                M[:, :, p] = c * Mp + s * Mq
                M[:, :, q] = c * Mq - s * Mp
                Rp, Rq = M[:, p, :].copy(), M[:, q, :].copy()
                M[:, p, :] = c * Rp + s * Rq
                M[:, q, :] = c * Rq - s * Rp
                Vp, Vq = V[:, p].copy(), V[:, q].copy()
                V[:, p] = c * Vp + s * Vq
                V[:, q] = c * Vq - s * Vp
        if not rotated:
            return V, M, sweep, True
    return V, M, max_sweeps, False
