"""End to end separation tests for every method, including failure modes
that follow from theory (so a change that silently breaks the theory fails)."""
import numpy as np
import pytest

from icalab import (METHODS, amari_index, amuse, fastica, infomax, jade,
                    match_sources, sobi)
from icalab.__main__ import benchmark, main
from icalab.fastica import NONLINEARITIES
from icalab.signals import (ar_gaussian_sources, nongaussian_sources,
                            random_mixing, waveform_sources)

HOS = ["fastica", "fastica-deflation", "infomax", "jade"]
SOS = ["amuse", "sobi"]
SEEDED = {"fastica": {"random_state": 0},
          "fastica-deflation": {"random_state": 0},
          "infomax": {"random_state": 0}}


def mixture(make, seed=0, n=5000, condition=None):
    S, _ = make(n_samples=n, seed=seed)
    A = random_mixing(S.shape[0], condition=condition, seed=seed + 1)
    return S, A, A @ S


@pytest.mark.parametrize("method", HOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_higher_order_methods_separate_iid_nongaussian(method, seed):
    S, A, X = mixture(nongaussian_sources, seed)
    res = METHODS[method](X, **SEEDED.get(method, {}))
    assert amari_index(res.unmixing, A) < 0.05
    _, _, corr = match_sources(res.sources, S)
    assert corr.min() > 0.98


@pytest.mark.parametrize("method", SOS)
def test_second_order_methods_separate_gaussian_ar(method):
    S, A, X = mixture(ar_gaussian_sources)
    res = METHODS[method](X)
    assert amari_index(res.unmixing, A) < 0.05


@pytest.mark.parametrize("method", HOS)
def test_higher_order_methods_cannot_separate_gaussian_sources(method):
    # Gaussian marginals: any rotation of the whitened data is equally
    # "independent" to a method that only looks at the marginals.
    _, A, X = mixture(ar_gaussian_sources)
    res = METHODS[method](X, **SEEDED.get(method, {}))
    assert amari_index(res.unmixing, A) > 0.1


@pytest.mark.parametrize("method", SOS)
def test_second_order_methods_cannot_separate_white_sources(method):
    # iid samples have zero autocorrelation at every lag > 0.
    _, A, X = mixture(nongaussian_sources)
    res = METHODS[method](X)
    assert amari_index(res.unmixing, A) > 0.1


@pytest.mark.parametrize("method", list(METHODS))
def test_waveform_demo_is_recovered_by_everyone(method):
    S, A, X = mixture(waveform_sources)
    res = METHODS[method](X, **SEEDED.get(method, {}))
    _, _, corr = match_sources(res.sources, S)
    assert corr.min() > 0.97


@pytest.mark.parametrize("fun", sorted(NONLINEARITIES))
@pytest.mark.parametrize("algorithm", ["symmetric", "deflation"])
def test_fastica_every_nonlinearity(fun, algorithm):
    _, A, X = mixture(nongaussian_sources, seed=3)
    res = fastica(X, algorithm=algorithm, fun=fun, random_state=0)
    assert res.converged
    assert amari_index(res.unmixing, A) < 0.06


def test_fastica_solution_is_a_fixed_point():
    _, _, X = mixture(nongaussian_sources)
    res = fastica(X, random_state=0, tol=1e-12, max_iter=2000)
    from icalab import whiten
    from icalab.preprocessing import sym_decorrelation
    Z, _ = whiten(X)
    W = res.rotation
    U = W @ Z
    g, dg = NONLINEARITIES["logcosh"](U)
    W_next = sym_decorrelation(g @ Z.T / Z.shape[1] - dg.mean(axis=1)[:, None] * W)
    assert np.allclose(np.abs(np.sum(W_next * W, axis=1)), 1.0, atol=1e-10)


def test_fastica_custom_nonlinearity_and_bad_arguments():
    _, A, X = mixture(nongaussian_sources)
    # G(u) = |u|^3 / 3, a contrast between log cosh and the kurtosis cube.
    abs_cube = lambda u, a: (u * np.abs(u), 2.0 * np.abs(u))
    res = fastica(X, fun=abs_cube, random_state=0)
    assert res.info["fun"] == "custom"
    assert amari_index(res.unmixing, A) < 0.05
    with pytest.raises(ValueError):
        fastica(X, fun="nope")
    with pytest.raises(ValueError):
        fastica(X, algorithm="nope")


def test_results_are_consistent_linear_maps():
    _, _, X = mixture(nongaussian_sources)
    for name, run in METHODS.items():
        res = run(X, **SEEDED.get(name, {}))
        assert np.allclose(res.transform(X), res.sources, atol=1e-9)
        assert np.allclose(res.reconstruct(), X, atol=1e-8)
        assert np.allclose(res.sources @ res.sources.T / X.shape[1],
                           np.eye(5), atol=0.05 if name == "infomax" else 1e-8)


def test_removing_a_source_with_reconstruct():
    S, A, X = mixture(waveform_sources)
    res = jade(X)
    perm, _, _ = match_sources(res.sources, S)
    edited = res.sources.copy()
    edited[perm[4]] = 0.0           # drop the impulsive noise component
    clean = res.reconstruct(edited)
    target = A[:, :4] @ S[:4]
    noise = A[:, 4:] @ S[4:]
    # The noise must be almost entirely removed, and nothing else touched.
    assert np.linalg.norm(clean - target) < 0.2 * np.linalg.norm(noise)
    assert np.linalg.norm(clean - target) < 0.1 * np.linalg.norm(target)


def test_jade_is_equivariant_to_the_mixing_matrix():
    # After whitening, JADE only sees an orthogonal mixture whose cumulants
    # are the same up to rotation, so separation quality does not depend on
    # how badly conditioned A is.
    S, _ = nongaussian_sources(n_samples=5000, seed=4)
    A1 = random_mixing(5, condition=2, seed=10)
    A2 = random_mixing(5, condition=1e4, seed=11)
    r1, r2 = jade(A1 @ S), jade(A2 @ S)
    assert amari_index(r1.unmixing, A1) == pytest.approx(
        amari_index(r2.unmixing, A2), abs=1e-6)
    _, _, corr = match_sources(r1.sources, r2.sources)
    assert corr.min() > 1 - 1e-6


def test_dimension_reduction_with_more_sensors_than_sources():
    S, _ = nongaussian_sources(n_samples=5000, seed=5)
    A = random_mixing(9, 5, seed=6)
    X = A @ S + 1e-3 * np.random.default_rng(0).standard_normal((9, 5000))
    for name in HOS:
        res = METHODS[name](X, n_components=5, **SEEDED.get(name, {}))
        assert res.sources.shape == (5, 5000)
        _, _, corr = match_sources(res.sources, S)
        assert corr.min() > 0.97


def test_extended_infomax_needed_for_sub_gaussian_sources():
    rng = np.random.default_rng(7)
    S = np.vstack([rng.uniform(-1, 1, 6000), np.sign(rng.standard_normal(6000)),
                   rng.uniform(-1, 1, 6000)])
    A = random_mixing(3, seed=8)
    ext = infomax(A @ S, random_state=0)
    plain = infomax(A @ S, extended=False, random_state=0)
    assert np.all(ext.info["signs"] == -1)
    assert amari_index(ext.unmixing, A) < 0.05
    assert amari_index(plain.unmixing, A) > 0.15


def test_sobi_is_more_robust_than_amuse_to_lag_choice():
    # AR(1) coefficients 0.9 and -0.9 have identical autocorrelation 0.81 at
    # lag 2, so AMUSE with tau=2 faces a repeated eigenvalue and returns an
    # arbitrary rotation of those two sources. SOBI also sees lag 1, where
    # they differ in sign, and separates everything.
    S, _ = ar_gaussian_sources(n_samples=8000, coefs=(0.9, -0.9, 0.5), seed=2)
    A = random_mixing(3, seed=3)
    X = A @ S
    bad = amuse(X, tau=2)
    assert bad.info["min_eigengap"] < 0.05
    assert amari_index(bad.unmixing, A) > 0.05
    assert amari_index(amuse(X, tau=1).unmixing, A) < 0.03
    assert amari_index(sobi(X).unmixing, A) < 0.03


def test_cli_benchmark_and_separate(tmp_path, capsys):
    table = benchmark(n_samples=2000, seed=0, out=open(tmp_path / "b.txt", "w"))
    assert table[("gaussian_ar", "sobi")] < table[("gaussian_ar", "jade")]
    assert table[("nongaussian_iid", "jade")] < table[("nongaussian_iid", "sobi")]
    S, A, X = mixture(nongaussian_sources, n=2000)
    np.savetxt(tmp_path / "x.csv", X.T, delimiter=",")
    main(["separate", str(tmp_path / "x.csv"), "--method", "jade",
          "--out", str(tmp_path / "s.csv")])
    est = np.loadtxt(tmp_path / "s.csv", delimiter=",").T
    _, _, corr = match_sources(est, S)
    assert corr.min() > 0.97
    main(["demo", "--method", "sobi", "--samples", "2000"])
    assert "Amari index" in capsys.readouterr().out
