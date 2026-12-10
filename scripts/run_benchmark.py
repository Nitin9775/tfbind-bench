#!/usr/bin/env python
"""Run the simulation benchmarks and write raw results to results/raw_<experiment>.csv.

Experiments
-----------
main : sweep the fraction of peaks that contain the motif (1.0 ... 0.05), with and without a
       planted adjacent-position dependency; all models.
weak : weak planted motif, PWM vs dinucleotide model only (does the richer site model help
       when the motif has a real dependency, and does it hurt when it does not?).

Usage:  python scripts/run_benchmark.py main --seeds 3 --workers 2
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from tfbind.benchmark import run_one  # noqa: E402


def job(args):
    warnings.filterwarnings("ignore")
    frac, dep, seed, kw = args
    return run_one(frac, dep, seed, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["main", "weak"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-pos", type=int, default=1500)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    if a.experiment == "main":
        fracs, kw = [1.0, 0.5, 0.25, 0.1, 0.05], dict(n_pos=a.n_pos)
    else:
        fracs, kw = [1.0, 0.5], dict(n_pos=a.n_pos, strong=0.6, weak=0.35, models=("pwm", "dinuc"))
    jobs = [(f, d, s, kw) for f, d, s in itertools.product(fracs, [False, True], range(a.seeds))]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"raw_{a.experiment}.csv"
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            pd.DataFrame(rows).to_csv(path, index=False)   # incremental: safe to inspect mid-run
            f, d, s, _ = futs[fut]
            print(f"[{n}/{len(jobs)}] frac={f} dependent={d} seed={s} done", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
