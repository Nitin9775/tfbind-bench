#!/usr/bin/env python
"""Run the full comparison on REAL ChIP-seq peaks (ENCODE narrowPeak + genome FASTA).

    python scripts/run_real.py \
        --peaks ENCFF....bed.gz --genome hg38.fa --name CTCF_K562 \
        --jaspar MA0139.1.jaspar --motif-width 19

What it does
------------
1. Takes the ``--top-peaks`` strongest peaks (by signalValue), 200 bp windows on the summit.
2. Negatives: windows 1.5-3 kb up/downstream of the summit that overlap no peak (so they share
   local chromatin/GC context), then GC-matched to the positives (separately for train/test).
3. Splits by chromosome (default test = chr8, chr9) so no train/test sequence overlap.
4. Fits GC-only, 6-mer LR, PWM (Gibbs), dinucleotide (EM) and CNN on the training chromosomes.
5. Evaluates on the held-out chromosomes with paired-bootstrap CIs, compares the learned motif
   with a JASPAR matrix (if given) and draws logos.

Outputs (in ``results/real_<name>/``): metrics.csv, logos.png, summary.md. Numbers in
summary.md come straight from this run - cite those, not anything else.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tfbind import pwm as P  # noqa: E402
from tfbind.evaluate import classification_metrics, paired_bootstrap_ci  # noqa: E402
from tfbind.models import CNNModel, DinucModel, GCOnly, KmerLR, PWMModel  # noqa: E402
from tfbind.seqio import (fetch_windows, gc_matched_sample, peak_windows,  # noqa: E402
                          read_narrowpeak)

STD_CHROM = re.compile(r"^chr([0-9]+|X)$")


def overlaps_any(chrom, starts, ends, peaks, pad=200):
    """True where [start,end) is within ``pad`` bp of ANY peak (sorted-interval lookup)."""
    out = np.zeros(len(chrom), dtype=bool)
    for c in np.unique(chrom):
        pk = peaks[peaks["chrom"] == c].sort_values("start")
        ps, pe = pk["start"].to_numpy(), np.maximum.accumulate(pk["end"].to_numpy())
        sel = np.flatnonzero(chrom == c)
        k = np.searchsorted(ps, ends[sel] + pad)       # peaks that start before window end + pad
        has = k > 0
        out[sel[has]] = pe[k[has] - 1] > starts[sel[has]] - pad
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--peaks", required=True, help="ENCODE narrowPeak / BED (.gz ok)")
    ap.add_argument("--genome", required=True, help="genome FASTA (pyfaidx builds the .fai index)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--jaspar", help="JASPAR-format matrix (.jaspar/.pfm) to compare against")
    ap.add_argument("--motif-width", type=int, default=19)
    ap.add_argument("--extra-widths", type=int, nargs="*", default=[],
                    help="widths of additional motifs to search for after masking the first "
                         "(for factors whose peaks carry several motifs, e.g. co-activators)")
    ap.add_argument("--width", type=int, default=200)
    ap.add_argument("--top-peaks", type=int, default=6000)
    ap.add_argument("--test-chroms", nargs="+", default=["chr8", "chr9"])
    ap.add_argument("--neg-ratio", type=int, default=10, help="candidate flank windows per peak")
    ap.add_argument("--max-gibbs", type=int, default=4000, help="positives used to fit the motif")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(a.seed)
    out = Path(a.out) / f"real_{a.name}"
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. positives ---------------------------------------------------------------------
    peaks = read_narrowpeak(a.peaks)
    peaks = peaks[peaks["chrom"].astype(str).str.match(STD_CHROM)].reset_index(drop=True)
    top = peaks.sort_values("signal", ascending=False).head(a.top_peaks)
    ch, st, en = peak_windows(top, a.width)
    Xp, keep = fetch_windows(a.genome, ch, st, en)
    pos_chr = ch[keep]
    dropped = len(top) - len(Xp)
    print(f"positives: {len(Xp)} peaks of {len(top)}"
          + (f" ({dropped} dropped: ran off a chromosome or contained N)" if dropped else ""))

    # ---- 2. negatives: nearby non-peak flanks ---------------------------------------------
    rep = np.repeat(np.arange(len(top)), a.neg_ratio)
    off = rng.choice([-1, 1], len(rep)) * rng.integers(1500, 3000, len(rep))
    ns = st[rep] + off
    nch, ne = ch[rep], ns + a.width
    bad = overlaps_any(nch, ns, ne, peaks) | (ns < 0)
    nch, ns, ne = nch[~bad], ns[~bad], ne[~bad]
    Xn, keepn = fetch_windows(a.genome, nch, ns, ne)
    neg_chr = nch[keepn]
    print(f"negative pool: {len(Xn)} windows")

    # ---- 3. chromosome split + GC matching ------------------------------------------------
    te_p, te_n = np.isin(pos_chr, a.test_chroms), np.isin(neg_chr, a.test_chroms)
    Xp_tr, Xp_te, pool_tr, pool_te = Xp[~te_p], Xp[te_p], Xn[~te_n], Xn[te_n]
    Xn_tr = pool_tr[gc_matched_sample(Xp_tr, pool_tr, rng)]
    Xn_te = pool_te[gc_matched_sample(Xp_te, pool_te, rng)]
    Xte = np.concatenate([Xp_te, Xn_te])
    yte = np.r_[np.ones(len(Xp_te)), np.zeros(len(Xn_te))]
    print(f"train: {len(Xp_tr)} pos / {len(Xn_tr)} neg   test ({','.join(a.test_chroms)}): "
          f"{len(Xp_te)} pos / {len(Xn_te)} neg")

    # ---- 4. models ------------------------------------------------------------------------
    Xp_fit = Xp_tr[rng.permutation(len(Xp_tr))[: a.max_gibbs]]
    models, scores = {}, {}
    models["GC only"] = GCOnly().fit(Xp_tr, Xn_tr)
    models["6-mer LR"] = KmerLR().fit(Xp_tr, Xn_tr)
    pm = PWMModel(a.motif_width, seed=a.seed).fit(Xp_fit, Xn_tr)
    models["PWM (Gibbs)"] = pm
    models["Dinucleotide (EM)"] = DinucModel(a.motif_width, seed=a.seed).fit(Xp_fit, Xn_tr, pwm_model=pm)
    cnn = None
    if not a.no_cnn and CNNModel.available():
        cnn = CNNModel(seed=a.seed, threads=2).fit(Xp_tr, Xn_tr)
        models["CNN"] = cnn
    for name, m in models.items():
        scores[name] = m.score(Xte)
        print(f"  {name:20s}", classification_metrics(yte, scores[name]))

    # ---- 5. evaluation --------------------------------------------------------------------
    rows = [dict(model=n, **classification_metrics(yte, s)) for n, s in scores.items()]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    cmp_rows = []
    for a_, b_ in [("PWM (Gibbs)", "6-mer LR"), ("Dinucleotide (EM)", "PWM (Gibbs)"),
                   ("CNN", "PWM (Gibbs)"), ("CNN", "6-mer LR")]:
        if a_ in scores and b_ in scores:
            d, lo, hi = paired_bootstrap_ci(yte, scores[a_], scores[b_])
            cmp_rows.append(f"| {a_} − {b_} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                            f"{'yes' if lo > 0 or hi < 0 else 'no'} |")

    # additional motifs: mask the sites of each found motif, then search again
    extra = []
    if a.extra_widths:
        from tfbind.gibbs import fit_motif

        mask = np.zeros(Xp_fit.shape, dtype=bool)

        def add_mask(fit):
            for i in np.flatnonzero(fit.p_site >= 0.5):
                mask[i, fit.site_pos[i]: fit.site_pos[i] + fit.width] = True

        add_mask(pm.fit_)
        for k, w_ in enumerate(a.extra_widths):
            f_ = fit_motif(Xp_fit, w_, pm.bg, X_ref=Xn_tr, mask=mask, seed=a.seed + 1 + k)
            extra.append(f_)
            add_mask(f_)
            print(f"  extra motif {k + 1} (width {w_}): gamma={f_.gamma:.3f} "
                  f"consensus={P.consensus(f_.pwm, 0.4)}")

    # logos
    panels = [("PWM (Gibbs)", pm.pwm), ("Dinucleotide (column marginals)", models["Dinucleotide (EM)"].site.pwm())]
    if cnn is not None:
        f = cnn.filter_pwms(Xp_tr, top=1)[0]
        panels.append((f"CNN filter {f[0]}", f[2]))
    jaspar_line = ""
    if a.jaspar:
        jname, jp = P.read_jaspar(a.jaspar)
        sims = {n: P.pwm_similarity(jp, p) for n, p in panels}
        # draw learned motifs in the reference's orientation and column frame
        panels = [(f"JASPAR {jname}", jp)] + [(n, P.orient_and_align(jp, p)) for n, p in panels]
        null = P.similarity_null(jp, n=200)
        jaspar_line = "\n".join(f"| {n} | {s[0]:.3f} |" for n, s in sims.items())
        jaspar_line = ("\n\n### Similarity to JASPAR (1 = identical; random-PWM baseline "
                       f"≈ {null:.3f})\n\n| learned motif | similarity |\n|---|---|\n" + jaspar_line)
    panels += [(f"extra motif {k + 1} (width {f_.width}), γ = {f_.gamma:.2f}", f_.pwm)
               for k, f_ in enumerate(extra)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(max(5, 0.4 * a.motif_width + 1), 2.1 * len(panels)))
    for ax, (t, p) in zip(np.atleast_1d(axes), panels):
        P.plot_logo(p, ax, t)
    fig.tight_layout()
    fig.savefig(out / "logos.png", dpi=160)

    g = pm.fit_.gamma
    extra_md = ""
    if extra:
        extra_md = ("\n## Additional motifs (found after masking earlier motifs; not used in the "
                    "classifiers above)\n\n| # | width | γ (fraction of peaks) | consensus |\n|---|---|---|---|\n"
                    + "\n".join(f"| {k + 1} | {f_.width} | {f_.gamma:.2f} | `{P.consensus(f_.pwm, 0.4)}` |"
                                for k, f_ in enumerate(extra)) + "\n")
    md = f"""# {a.name}: real ChIP-seq run

* peaks: {a.peaks} (top {len(Xp)} by signalValue, {a.width} bp around summit)
* genome: {a.genome}
* train / test: {len(Xp_tr)} / {len(Xp_te)} positives (test chromosomes: {', '.join(a.test_chroms)})
* negatives: non-peak flanks 1.5-3 kb from the summit, GC-matched; seed {a.seed}
* estimated fraction of peaks carrying the learned motif (gamma): **{g:.2f}**
* learned consensus (PWM): `{P.consensus(pm.pwm, 0.4)}`

## Held-out performance (test chromosomes)

{metrics.round(4).to_markdown(index=False)}

## Paired bootstrap on the test set (500 resamples, AUROC difference)

| comparison | mean diff | 95% CI | CI excludes 0 |
|---|---|---|---|
{chr(10).join(cmp_rows)}
{jaspar_line}
{extra_md}"""
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(f"\nwrote {out}/summary.md, metrics.csv, logos.png")


if __name__ == "__main__":
    main()
