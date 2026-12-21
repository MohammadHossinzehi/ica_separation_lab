"""JADE: Joint Approximate Diagonalisation of Eigenmatrices (Cardoso, 1993).

For whitened data z the fourth order cumulant tensor is

    Q_ijpq = E[z_i z_j z_p z_q] - d_ij d_pq - d_ip d_jq - d_iq d_jp.

If z = R s with independent s, Q is diagonal in the source basis, so every
"slice" Q(M) = sum_pq Q_ijpq M_pq is diagonalised by R^T. Folding Q into a
symmetric k^2 x k^2 matrix and keeping its k dominant eigenmatrices gives a
small set of matrices that carries all the separating information; jointly
diagonalising them yields the rotation.
"""
from __future__ import annotations

import numpy as np

from .jointdiag import joint_diagonalize
from .preprocessing import whiten
from .result import ICAResult, build_result


def cumulant_tensor(Z) -> np.ndarray:
    """Fourth order cumulant tensor (k, k, k, k) of whitened data Z (k, T)."""
    k, T = Z.shape
    m4 = np.einsum("it,jt,pt,qt->ijpq", Z, Z, Z, Z, optimize=True) / T
    I = np.eye(k)
    return (m4
            - np.einsum("ij,pq->ijpq", I, I)
            - np.einsum("ip,jq->ijpq", I, I)
            - np.einsum("iq,jp->ijpq", I, I))


def cumulant_eigenmatrices(Z, n_matrices=None):
    """The n dominant eigenmatrices of the cumulant tensor, scaled by eigenvalue."""
    k = Z.shape[0]
    Q = cumulant_tensor(Z).reshape(k * k, k * k)
    Q = 0.5 * (Q + Q.T)
    lam, U = np.linalg.eigh(Q)
    n = k if n_matrices is None else int(n_matrices)
    idx = np.argsort(np.abs(lam))[::-1][:n]
    mats = np.array([lam[i] * U[:, i].reshape(k, k) for i in idx])
    return 0.5 * (mats + mats.transpose(0, 2, 1)), lam[idx]


def jade(X, n_components=None, n_matrices=None, eps=None, max_sweeps=200,
         whiten_method="pca") -> ICAResult:
    """Run JADE on X shaped (n_channels, n_samples).

    n_matrices defaults to k (Cardoso's choice); passing k*(k+1)//2 keeps the
    full eigen decomposition, which is slower but occasionally more stable
    when several sources have near zero kurtosis.
    """
    Z, wh = whiten(X, n_components, method=whiten_method)
    T = Z.shape[1]
    mats, lam = cumulant_eigenmatrices(Z, n_matrices)
    if eps is None:
        eps = 1.0 / np.sqrt(T) / 100.0
    V, _, sweeps, ok = joint_diagonalize(mats, eps=eps, max_sweeps=max_sweeps)
    return build_result(V.T, Z, wh, "jade", sweeps, ok,
                        {"eigenvalues": lam})
