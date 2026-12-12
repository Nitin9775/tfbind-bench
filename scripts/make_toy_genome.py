#!/usr/bin/env python
"""Build a small SYNTHETIC genome + narrowPeak + JASPAR file to smoke-test scripts/run_real.py.

Nothing here is biological: it exists so the real-data code path (FASTA fetch, chromosome
split, flank negatives, narrowPeak parsing, JASPAR comparison) can be tested without
downloading ENCODE/UCSC data. Results on it say nothing about real transcription factors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfbind.seqio import decode, revcomp  # noqa: E402
from tfbind.simulate import BackgroundGenerator, make_motif_a, make_motif_b  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy_data")
    ap.add_argument("--n-chrom", type=int, default=12)
    ap.add_argument("--chrom-len", type=int, default=400_000)
    ap.add_argument("--peaks-per-chrom", type=int, default=250)
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of peaks with motif A")
    ap.add_argument("--frac-b", type=float, default=0.0, help="fraction of peaks with a second motif B")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen, motif, motif_b = BackgroundGenerator(), make_motif_a(), make_motif_b()
    w = motif.width

    names = [f"chr{i}" for i in range(1, a.n_chrom + 1)]
    peak_lines, fasta = [], []
    for c in names:
        # build chromosome from 1 kb background blocks
        blocks = gen.generate(a.chrom_len // 1000, 1000, 0.41, 0.05, rng)
        chrom = blocks.ravel().copy()
        centres = np.sort(rng.choice(np.arange(5_000, a.chrom_len - 5_000, 1_000),
                                     a.peaks_per_chrom, replace=False))   # >= 1 kb apart
        for k, cen in enumerate(centres):
            # peaks are GC-richer, like real ones
            seg = gen.generate(1, 400, 0.46, 0.04, rng)[0]
            chrom[cen - 200: cen + 200] = seg
            if rng.random() < a.frac:
                site = motif.sample(1, rng)[0]
                site = site if rng.random() < 0.5 else revcomp(site)
                p = int(np.clip(rng.normal(cen - w / 2, 20), cen - 90, cen + 90 - w))
                chrom[p:p + w] = site
            if rng.random() < a.frac_b:
                # motif B at a random position; it can occasionally overwrite part of an A site,
                # which is fine for a smoke test (the ground-truth simulator in simulate.py avoids it)
                site = motif_b.sample(1, rng)[0]
                site = site if rng.random() < 0.5 else revcomp(site)
                pb = cen + int(rng.integers(-95, 95 - motif_b.width))
                chrom[pb:pb + motif_b.width] = site
            sig = float(rng.gamma(3, 5))
            peak_lines.append(f"{c}\t{cen - 150}\t{cen + 150}\tpeak{len(peak_lines)}\t0\t.\t"
                              f"{sig:.3f}\t5\t5\t150")
        fasta.append(f">{c}\n" + "\n".join(decode(chrom[i:i + 60]) for i in range(0, len(chrom), 60)))
    (out / "toy_genome.fa").write_text("\n".join(fasta) + "\n", encoding="utf-8")
    (out / "toy_peaks.narrowPeak").write_text("\n".join(peak_lines) + "\n", encoding="utf-8")
    pwm = motif.effective_pwm()
    counts = np.round(pwm * 1000).astype(int)
    jas = ">MA_TOY.1 SynthMotif-A\n" + "\n".join(
        f"{b} [ " + " ".join(str(v) for v in counts[:, i]) + " ]" for i, b in enumerate("ACGT")) + "\n"
    (out / "toy_motif.jaspar").write_text(jas, encoding="utf-8")
    print(f"wrote {out}/toy_genome.fa, toy_peaks.narrowPeak, toy_motif.jaspar "
          f"({len(peak_lines)} peaks)")


if __name__ == "__main__":
    main()
