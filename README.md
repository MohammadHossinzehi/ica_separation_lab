# icalab

Blind source separation from first principles in NumPy. Five classic algorithms (FastICA, extended Infomax, JADE, AMUSE and SOBI), the machinery they share (whitening, Jacobi joint diagonalisation, fourth order cumulants, lagged covariances) and an evaluation toolkit (Amari index, optimal source matching with a hand written Hungarian solver), all in about 900 lines with NumPy as the only dependency.

## The problem

You record `n` channels that are each an unknown linear blend of `n` unknown signals: microphones in a room full of speakers, EEG electrodes picking up eye blinks and muscle noise on top of brain activity, sensors on a machine that vibrates at several frequencies. In matrix form `X = A S`, and you know neither `A` nor `S`.

That is unsolvable in general, but it becomes solvable when the sources are statistically independent and carry some structure that a Gaussian blend destroys. There are two kinds of structure to exploit, and this repo implements both families:

| family | uses | methods | fails when |
|---|---|---|---|
| higher order statistics | non Gaussian marginals | FastICA, Infomax, JADE | sources are Gaussian |
| second order statistics | different autocorrelations over time | AMUSE, SOBI | samples are white in time |

The test suite checks both the successes **and** the failures, because a method that "works" where theory says it cannot is a bug.

## Quick start

```bash
pip install numpy pytest          # the only requirements
python -m icalab benchmark        # every method on three scenarios
python -m icalab demo --method jade
python -m pytest -q               # 65 tests, about 6 seconds
```

Or from Python, with data shaped `(n_channels, n_samples)`:

```python
import numpy as np
from icalab import fastica, sobi, amari_index, match_sources
from icalab.signals import waveform_sources, random_mixing

S, kinds = waveform_sources(n_samples=5000)
A = random_mixing(5, seed=1)
X = A @ S

res = fastica(X, random_state=0)       # or jade(X), infomax(X), sobi(X), amuse(X)
print(amari_index(res.unmixing, A))    # 0 means perfect separation
perm, signs, corr = match_sources(res.sources, S)

clean = res.sources.copy()
clean[perm[4]] = 0                     # drop the noise component ...
X_denoised = res.reconstruct(clean)    # ... and map back to channel space
```

To unmix your own recording, save it as a CSV with one row per sample and one column per channel:

```bash
python -m icalab separate recording.csv --method sobi --out sources.csv
```

## Benchmark

Output of `python -m icalab benchmark` (Amari index, lower is better, 5000 samples):

| scenario | FastICA sym | FastICA defl | Infomax ext | JADE | AMUSE | SOBI |
|---|---|---|---|---|---|---|
| iid non Gaussian (Laplace, t5, uniform, binary, arcsine) | **0.010** | 0.011 | 0.018 | 0.017 | 0.403 | 0.435 |
| waveforms (sine, square, sawtooth, AM, Laplace noise) | 0.011 | 0.014 | 0.016 | 0.013 | 0.022 | **0.006** |
| Gaussian AR(1), coefficients 0.95, 0.6, -0.5, 0.2 | 0.338 | 0.189 | 0.523 | 0.209 | **0.011** | 0.016 |

The table is the whole story of the field in nine numbers: higher order methods are blind to Gaussian sources no matter how different their spectra are, second order methods are blind to white sources no matter how non Gaussian they are, and on real signals that have both kinds of structure everyone does well.

## What is inside

```
icalab/
  preprocessing.py   centering, PCA and ZCA whitening with rank detection, (W W^T)^-1/2 W
  fastica.py         FastICA fixed point, symmetric and deflation, logcosh / exp / cube / custom
  infomax.py         natural gradient Infomax, extended version with sub/super Gaussian switching
  jade.py            fourth order cumulant tensor, eigenmatrix reduction, JADE
  sobi.py            lagged covariances, AMUSE, SOBI
  jointdiag.py       Cardoso Souloumiac Jacobi joint diagonalisation
  metrics.py         Amari index, Hungarian assignment, source matching, kurtosis, negentropy
  signals.py         reproducible test sources and mixing matrices
  result.py          ICAResult: sources, unmixing, mixing, transform(), reconstruct()
  __main__.py        CLI
```

## Design decisions

**One pipeline, five rotations.** Every method first whitens the data, which solves half the problem: after whitening the remaining mixing is an orthogonal rotation. Each algorithm is then just a different way of choosing that rotation, and all of them return the same `ICAResult`, so they can be swapped and compared with one line.

**Joint diagonalisation is shared.** JADE and SOBI look unrelated (cumulants versus time lags) but both reduce to finding one rotation that makes a set of symmetric matrices as diagonal as possible. `jointdiag.py` implements Cardoso and Souloumiac's Jacobi method once: each Givens angle has a closed form optimum, so every rotation is guaranteed not to increase the off diagonal mass, and a test checks exactly that monotonicity sweep by sweep.

**JADE keeps Cardoso's eigenmatrix trick.** The `k x k x k x k` cumulant tensor is folded into a `k^2 x k^2` symmetric matrix, and only its `k` dominant eigenmatrices (scaled by their eigenvalues) are jointly diagonalised. That shrinks the problem from `k(k+1)/2` matrices to `k` with no loss of separating information.

**Symmetric FastICA tests convergence up to sign.** A component flipping sign between iterations is still the same component, so the stopping rule is `max |abs(<w_new, w_old>) - 1| < tol`. A test verifies that the returned matrix really is a fixed point of the update.

**Infomax anneals by angle, and restarts on divergence.** The learning rate drops whenever two consecutive epoch updates point more than 60 degrees apart (the oscillation signature), and a blow up restarts from the identity with half the rate. Rows are normalised at the end so every method returns unit variance sources.

**No SciPy.** The Hungarian solver used to pair estimated with true sources is a from scratch `O(n^3)` shortest augmenting path implementation, tested against brute force over all permutations.

## Testing

`tests/test_core.py` covers the building blocks:

* whitening produces identity covariance, detects rank, truncates by variance, and ZCA stays close to the input channels;
* `sym_decorrelation` equals the polar factor `U V^T` from the SVD;
* joint diagonalisation recovers an exactly jointly diagonalisable set to machine precision, reduces to `eigh` for one matrix, and never increases the off diagonal mass;
* the cumulant tensor vanishes for Gaussian data, has all the index symmetries, and its diagonal equals the textbook excess kurtosis (`-1.2` uniform, `3` Laplace);
* Hungarian matches brute force on 240 random matrices and passes a pairwise swap optimality certificate at `n = 30`;
* the Amari index is exactly zero for scaled permutations and invariant to rescaling.

`tests/test_methods.py` runs the algorithms end to end:

* every higher order method separates iid non Gaussian mixtures over three seeds, and every second order method separates Gaussian AR mixtures;
* the theoretical **failure** cases are asserted too, in both directions;
* every FastICA nonlinearity and both strategies converge; a custom contrast works;
* plain Infomax fails on sub Gaussian sources while the extended version detects them (all signs `-1`) and succeeds;
* AMUSE fails when two sources share the same autocorrelation at the chosen lag (`0.9^2 = (-0.9)^2`) while SOBI, looking at many lags, does not;
* JADE gives identical results for mixing matrices with condition number 2 and 10^4 (equivariance);
* dimension reduction with nine noisy sensors and five sources; denoising by zeroing a component and reconstructing;
* the CLI end to end through a CSV round trip.

## References

* A. Hyvarinen and E. Oja, *Independent component analysis: algorithms and applications*, Neural Networks, 2000.
* A. J. Bell and T. J. Sejnowski, *An information maximisation approach to blind separation and blind deconvolution*, 1995; T. W. Lee, M. Girolami and T. J. Sejnowski, *Independent component analysis using an extended infomax algorithm*, 1999.
* J. F. Cardoso and A. Souloumiac, *Blind beamforming for non Gaussian signals*, 1993, and *Jacobi angles for simultaneous diagonalization*, 1996.
* L. Tong et al., *AMUSE*, 1991; A. Belouchrani et al., *A blind source separation technique using second order statistics*, 1997.
* S. Amari, A. Cichocki and H. H. Yang, *A new learning algorithm for blind signal separation*, 1996.

## License

MIT
