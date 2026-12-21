"""Reproducible synthetic sources and mixing matrices for tests and demos."""
from __future__ import annotations

import numpy as np


def _standardise(S):
    S = S - S.mean(axis=1, keepdims=True)
    return S / S.std(axis=1, keepdims=True)


def nongaussian_sources(n_samples=5000, seed=0):
    """Five iid, non Gaussian sources: two super and three sub Gaussian.

    Returns (S, kinds). The samples are independent in time, so methods
    that rely on temporal structure (AMUSE, SOBI) have nothing to work with.
    """
    rng = np.random.default_rng(seed)
    T = n_samples
    S = np.vstack([
        rng.laplace(size=T),                       # super Gaussian
        rng.standard_t(5, size=T),                 # super Gaussian, heavy tail
        rng.uniform(-1, 1, size=T),                # sub Gaussian
        np.sign(rng.standard_normal(T)),           # binary, strongly sub
        np.sin(rng.uniform(0, 2 * np.pi, size=T)), # arcsine, sub Gaussian
    ])
    kinds = ["laplace", "student_t5", "uniform", "binary", "arcsine"]
    return _standardise(S), kinds


def waveform_sources(n_samples=5000, seed=0):
    """Four deterministic waveforms plus impulsive noise, the classic demo."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 40, n_samples)
    S = np.vstack([
        np.sin(2 * t),
        np.sign(np.sin(3 * t)),
        2 * ((1.5 * t) % 1) - 1,                   # sawtooth
        np.sin(5 * t) * np.sin(0.4 * t),           # amplitude modulated
        rng.laplace(size=n_samples),
    ])
    kinds = ["sine", "square", "sawtooth", "am", "laplace_noise"]
    return _standardise(S), kinds


def ar_gaussian_sources(n_samples=5000, coefs=(0.95, 0.6, -0.5, 0.2), seed=0):
    """Gaussian AR(1) sources with distinct coefficients.

    Every marginal is exactly Gaussian, so higher order ICA is blind to
    them, but their autocorrelations rho^tau differ, which SOBI exploits.
    """
    rng = np.random.default_rng(seed)
    k = len(coefs)
    S = np.zeros((k, n_samples))
    e = rng.standard_normal((k, n_samples))
    for i, a in enumerate(coefs):
        x = e[i, 0] / np.sqrt(1 - a * a)
        for t in range(n_samples):
            x = a * x + e[i, t]
            S[i, t] = x
    return _standardise(S), [f"ar1({a})" for a in coefs]


def random_mixing(n_channels, n_sources=None, condition=None, seed=0):
    """Random mixing matrix; condition fixes its 2 norm condition number."""
    rng = np.random.default_rng(seed)
    n_sources = n_channels if n_sources is None else n_sources
    A = rng.standard_normal((n_channels, n_sources))
    if condition is not None:
        U, _, Vt = np.linalg.svd(A, full_matrices=False)
        s = np.geomspace(1.0, 1.0 / condition, min(A.shape))
        A = (U * s) @ Vt
    return A
