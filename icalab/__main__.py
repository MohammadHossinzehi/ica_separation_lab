"""Command line interface.

    python -m icalab benchmark            compare every method on three scenarios
    python -m icalab separate in.csv      unmix a CSV (rows = samples, cols = channels)
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import METHODS, amari_index, match_sources
from .signals import (ar_gaussian_sources, nongaussian_sources,
                      random_mixing, waveform_sources)

SCENARIOS = {
    "nongaussian_iid": nongaussian_sources,
    "waveforms": waveform_sources,
    "gaussian_ar": ar_gaussian_sources,
}

KWARGS = {"fastica": {"random_state": 0}, "fastica-deflation": {"random_state": 0},
          "infomax": {"random_state": 0}}


def benchmark(n_samples: int, seed: int, out=sys.stdout):
    names = list(METHODS)
    print(f"Amari index (0 = perfect), n_samples={n_samples}, seed={seed}",
          file=out)
    print(f"{'scenario':<18}" + "".join(f"{m:>19}" for m in names), file=out)
    table = {}
    for scen, make in SCENARIOS.items():
        S, _ = make(n_samples=n_samples, seed=seed)
        A = random_mixing(S.shape[0], seed=seed + 1)
        X = A @ S
        row = []
        for m in names:
            t0 = time.perf_counter()
            res = METHODS[m](X, **KWARGS.get(m, {}))
            dt = time.perf_counter() - t0
            ai = amari_index(res.unmixing, A)
            table[(scen, m)] = ai
            row.append(f"{ai:>10.4f} ({dt:5.2f}s)")
        print(f"{scen:<18}" + "".join(f"{c:>19}" for c in row), file=out)
    return table


def separate(path, method, out_path, n_components):
    X = np.loadtxt(path, delimiter=",", ndmin=2).T
    res = METHODS[method](X, n_components=n_components,
                          **KWARGS.get(method, {}))
    np.savetxt(out_path, res.sources.T, delimiter=",", fmt="%.8g")
    print(f"{method}: {res.sources.shape[0]} sources written to {out_path} "
          f"(converged={res.converged}, iterations={res.n_iter})")


def demo(method, n_samples, seed):
    S, kinds = waveform_sources(n_samples=n_samples, seed=seed)
    A = random_mixing(S.shape[0], seed=seed + 1)
    res = METHODS[method](A @ S, **KWARGS.get(method, {}))
    perm, signs, corr = match_sources(res.sources, S)
    print(f"{method}: Amari index {amari_index(res.unmixing, A):.4f}")
    for i, kind in enumerate(kinds):
        print(f"  true {kind:<14} <- estimate #{perm[i]} "
              f"sign {int(signs[i]):+d}  |corr| = {corr[i]:.5f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="icalab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="compare all methods")
    b.add_argument("--samples", type=int, default=5000)
    b.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("demo", help="separate mixed waveforms with one method")
    d.add_argument("--method", choices=list(METHODS), default="fastica")
    d.add_argument("--samples", type=int, default=5000)
    d.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("separate", help="unmix a CSV file")
    s.add_argument("csv")
    s.add_argument("--method", choices=list(METHODS), default="fastica")
    s.add_argument("--out", default="sources.csv")
    s.add_argument("--components", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "benchmark":
        benchmark(args.samples, args.seed)
    elif args.cmd == "demo":
        demo(args.method, args.samples, args.seed)
    else:
        separate(args.csv, args.method, args.out, args.components)


if __name__ == "__main__":
    main()
