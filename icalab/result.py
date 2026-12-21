"""Common result container returned by every separation method."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .preprocessing import Whitener


@dataclass
class ICAResult:
    """Output of a blind source separation run.

    sources : (k, n_samples) estimated sources, unit variance, zero mean.
    unmixing : (k, n_channels) full unmixing matrix, sources = unmixing (X - mean).
    mixing : (n_channels, k) estimated mixing matrix, X - mean ~= mixing sources.
    rotation : (k, k) matrix found in the whitened space (orthogonal for all
        methods except Infomax, whose rows are only normalised).
    n_iter : iterations (or sweeps) used; per component for deflation FastICA.
    converged : whether the stopping rule was met before the iteration cap.
    info : method specific extras (for example the Infomax kurtosis signs).
    """

    sources: np.ndarray
    unmixing: np.ndarray
    mixing: np.ndarray
    rotation: np.ndarray
    whitener: Whitener
    method: str
    n_iter: object
    converged: bool
    info: dict = field(default_factory=dict)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the learned unmixing to new data with the same channels."""
        X = np.asarray(X, dtype=float)
        return self.unmixing @ (X - self.whitener.mean[:, None])

    def reconstruct(self, sources: np.ndarray | None = None) -> np.ndarray:
        """Map (possibly edited) sources back to channel space."""
        S = self.sources if sources is None else np.asarray(sources, float)
        return self.mixing @ S + self.whitener.mean[:, None]


def build_result(R, Z, wh, method, n_iter, converged, info=None) -> ICAResult:
    R = np.asarray(R, dtype=float)
    unmixing = R @ wh.K
    # R is orthogonal for every method except Infomax, where inv(R) is
    # still the exact inverse map; inv also covers the orthogonal case.
    mixing = wh.dewhiten @ np.linalg.inv(R)
    return ICAResult(
        sources=R @ Z,
        unmixing=unmixing,
        mixing=mixing,
        rotation=R,
        whitener=wh,
        method=method,
        n_iter=n_iter,
        converged=bool(converged),
        info=info or {},
    )
