#!/usr/bin/env python
"""Turn results/raw_*.csv into figures and markdown tables; draw recovered-motif logos.

    python scripts/make_figures.py            # tables + benchmark figures
    python scripts/make_figures.py --logos    # also re-fit and draw the motif-logo figures
"""

from __future__ import annotations

import argparse
import os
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

COL = {"6-mer LR": "#8c564b", "PWM (Gibbs)": "#1f77b4", "Dinucleotide (EM)": "#2ca02c",
       "CNN": "#d62728", "GC only (matched negs)": "#7f7f7f", "GC only (unmatched negs)": "#bbbbbb",
       "Oracle": "black"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def agg(df, cols):
    g = df.groupby(["dependent", "frac", "model"])[cols].agg(["mean", "std", "count"])
    return g


def fig_main(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    fracs = sorted(df["frac"].unique(), reverse=True)
    for ax, dep in zip(axes, [False, True]):
        d = df[df["dependent"] == dep]
        for m in ["GC only (unmatched negs)", "GC only (matched negs)", "6-mer LR", "PWM (Gibbs)",
                  "Dinucleotide (EM)", "CNN"]:
            s = d[d["model"] == m]
            if s.empty:
                continue
            g = s.groupby("frac")["auroc"].agg(["mean", "std"]).reindex(fracs)
            ax.errorbar(range(len(fracs)), g["mean"], g["std"], marker="o", ms=4, lw=1.4, capsize=2,
                        color=COL[m], label=m, ls=":" if "unmatched" in m else "-")
        ceil = d.groupby("frac")["ceiling"].mean().reindex(fracs)
        ax.plot(range(len(fracs)), ceil, "k--", lw=1, label="ceiling (perfect motif detector)")
        ax.set_xticks(range(len(fracs)))
        ax.set_xticklabels([f"{int(f * 100)}%" for f in fracs])
        ax.set_xlabel("fraction of peaks that contain the motif")
        ax.set_title("motif with an adjacent-position dependency" if dep else "independent-column motif",
                     fontsize=9)
        ax.set_ylim(0.45, 1.02)
    axes[0].set_ylabel("held-out AUROC (GC-matched negatives)")
    axes[1].legend(fontsize=7, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig1_auroc_vs_fraction.png", dpi=170)
    plt.close(fig)


def fig_recovery(df, out):
    d = df[(df["model"] == "PWM (Gibbs)")]
    fracs = sorted(d["frac"].unique(), reverse=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for dep, c, lab in [(False, "#1f77b4", "independent"), (True, "#ff7f0e", "dependent")]:
        s = d[d["dependent"] == dep]
        for ax, key in zip(axes, ["pwm_similarity", "site_recall", "gamma_est"]):
            g = s.groupby("frac")[key].agg(["mean", "std"]).reindex(fracs)
            ax.errorbar(range(len(fracs)), g["mean"], g["std"], marker="o", ms=4, capsize=2, color=c,
                        label=lab)
    null = d["pwm_similarity_null"].mean()
    axes[0].axhline(null, color="gray", ls="--", lw=1)
    axes[0].text(0.05, null + 0.01, "random-PWM baseline", fontsize=7, color="gray")
    axes[0].set_ylabel("similarity to planted PWM")
    axes[1].set_ylabel("site recall (±3 bp)")
    axes[2].plot(range(len(fracs)), fracs, "k--", lw=1, label="true fraction")
    axes[2].set_ylabel("estimated fraction of peaks with motif (γ)")
    for ax, t in zip(axes, ["motif recovery", "site recovery", "γ estimate"]):
        ax.set_xticks(range(len(fracs)))
        ax.set_xticklabels([f"{int(f * 100)}%" for f in fracs])
        ax.set_xlabel("true fraction of peaks with motif")
        ax.set_title(t, fontsize=9)
    axes[0].set_ylim(0.5, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_motif_recovery.png", dpi=170)
    plt.close(fig)


def fig_negatives(df, out):
    d = df[(df["dependent"] == False) & (df["frac"] == 0.5)]  # noqa: E712
    names, un, mt = [], [], []
    # GC-only: the "unmatched" bar is a GC model trained+tested with random negatives; the
    # "matched" bar is a GC model trained+tested with GC-matched negatives
    g_un = d[d["model"] == "GC only (unmatched negs)"]["auroc"].mean()
    g_mt = d[d["model"] == "GC only (matched negs)"]["auroc"].mean()
    names.append("GC only"), un.append(g_un), mt.append(g_mt)
    for m in ["6-mer LR", "PWM (Gibbs)", "Dinucleotide (EM)", "CNN"]:
        s = d[d["model"] == m]
        if len(s):
            names.append(m), un.append(s["auroc_unmatched_neg"].mean()), mt.append(s["auroc"].mean())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - 0.2, un, 0.4, color="#bbbbbb", label="random (GC-unmatched) negatives")
    ax.bar(x + 0.2, mt, 0.4, color="#1f77b4", label="GC-matched negatives")
    ax.axhline(0.5, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("held-out AUROC")
    ax.set_title("Motif present in 50% of peaks: a GC-only model scores like a motif model "
                 "unless negatives are GC-matched", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_negative_selection.png", dpi=170)
    plt.close(fig)


def fig_weak(dfw, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, key, title in zip(axes, ["auroc", "within_auroc"],
                              ["overall AUROC", "AUROC separating motif-bearing from motif-free peaks"]):
        labels, w = [], 0.35
        lo = dfw[key].min()
        ax.set_ylim(max(0.4, lo - 0.05), min(1.0, dfw[key].max() + 0.04))
        for i, (dep, frac) in enumerate([(f_dep, f) for f in sorted(dfw["frac"].unique(), reverse=True)
                                         for f_dep in (False, True)]):
            s = dfw[(dfw["dependent"] == dep) & (dfw["frac"] == frac)]
            if s[key].isna().all():
                ax.text(i, ax.get_ylim()[0] + 0.01, "n/a\n(every peak\nhas the motif)", ha="center",
                        va="bottom", fontsize=7, color="gray")
            for j, m in enumerate(["PWM (Gibbs)", "Dinucleotide (EM)"]):
                v = s[s["model"] == m][key]
                if v.notna().any():
                    ax.bar(i + (j - 0.5) * w, v.mean(), w, yerr=v.std(), color=COL[m], capsize=2,
                           label=m if i == 0 else None)
            labels.append(f"{'dep.' if dep else 'indep.'}\n{int(frac * 100)}%")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        lo = dfw[key].min()
        ax.set_ylim(max(0.4, lo - 0.05), min(1.0, dfw[key].max() + 0.04))
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Weak planted motif: does a dinucleotide site model help?", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_dinucleotide_weak_motif.png", dpi=170)
    plt.close(fig)


def tables(df, dfw, out):
    lines = ["# Simulation benchmark summary (mean ± s.d. over seeds)\n",
             "Held-out AUROC with GC-matched negatives. `ceiling` = best any motif detector can do.\n"]
    for dep in (False, True):
        d = df[df["dependent"] == dep]
        piv = d.pivot_table(index="model", columns="frac", values="auroc", aggfunc=["mean", "std"])
        fr = sorted(d["frac"].unique(), reverse=True)
        lines.append(f"\n## {'Dependent' if dep else 'Independent'}-column motif: AUROC\n")
        lines.append("| model | " + " | ".join(f"{int(f * 100)}%" for f in fr) + " |")
        lines.append("|---|" + "---|" * len(fr))
        order = ["GC only (unmatched negs)", "GC only (matched negs)", "6-mer LR", "PWM (Gibbs)",
                 "Dinucleotide (EM)", "CNN", "Oracle"]
        for m in order:
            if m in piv.index:
                lines.append(f"| {m} | " + " | ".join(
                    f"{piv.loc[m, ('mean', f)]:.3f} ± {piv.loc[m, ('std', f)]:.3f}" for f in fr) + " |")
        ceil = d.groupby("frac")["ceiling"].mean()
        lines.append("| *ceiling* | " + " | ".join(f"{ceil[f]:.3f}" for f in fr) + " |")
    rec = df[df["model"] == "PWM (Gibbs)"]
    lines.append("\n## Motif recovery by the Gibbs sampler (mean over seeds, both motif types)\n")
    lines.append("| true fraction | PWM similarity | random baseline | site recall | site precision | γ estimate |")
    lines.append("|---|---|---|---|---|---|")
    for f in sorted(rec["frac"].unique(), reverse=True):
        r = rec[rec["frac"] == f]
        lines.append(f"| {int(f * 100)}% | {r['pwm_similarity'].mean():.3f} | {r['pwm_similarity_null'].mean():.3f} | "
                     f"{r['site_recall'].mean():.2f} | {r['site_precision'].mean():.2f} | {r['gamma_est'].mean():.3f} |")
    cnn = df[df["model"] == "CNN"]
    if len(cnn):
        lines.append(f"\nBest CNN filter similarity to planted PWM: {cnn['pwm_similarity'].mean():.3f} "
                     f"(mean over runs).\n")
    if dfw is not None and len(dfw):
        lines.append("\n## Weak motif: dinucleotide vs PWM site model (paired by seed)\n")
        lines.append("| motif | frac | metric | PWM | Dinucleotide | Δ (Din − PWM) | seeds improved |")
        lines.append("|---|---|---|---|---|---|---|")
        for dep in (False, True):
            for f in sorted(dfw["frac"].unique(), reverse=True):
                s = dfw[(dfw["dependent"] == dep) & (dfw["frac"] == f)]
                for key in ["auroc", "within_auroc"]:
                    a = s[s["model"] == "PWM (Gibbs)"].set_index("seed")[key]
                    b = s[s["model"] == "Dinucleotide (EM)"].set_index("seed")[key]
                    dlt = (b - a).dropna()
                    if dlt.empty:          # e.g. within-peak AUROC when every peak has the motif
                        continue
                    lines.append(f"| {'dependent' if dep else 'independent'} | {int(f * 100)}% | {key} | "
                                 f"{a.mean():.3f} | {b.mean():.3f} | {dlt.mean():+.4f} ± {dlt.std():.4f} | "
                                 f"{int((dlt > 0).sum())}/{len(dlt)} |")
    (out / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def logos(out):
    """Re-fit a few motifs and draw them against the planted truth."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tfbind.background import MarkovBackground
    from tfbind.gibbs import discover_motifs, fit_motif
    from tfbind.seqio import gc_matched_sample
    from tfbind.simulate import simulate_chipseq

    warnings.filterwarnings("ignore")
    rows = []
    for frac in (1.0, 0.25, 0.1, 0.05):
        sim = simulate_chipseq(1500, 15000, frac_a=frac, seed=101)
        pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
        neg = pool[gc_matched_sample(pos, pool, np.random.default_rng(0))]
        bg = MarkovBackground(2).fit(neg)
        fit = fit_motif(pos, 18, bg, X_ref=neg, seed=0)
        truth = sim.motif_a.effective_pwm()
        sim_ = P.pwm_similarity(truth, fit.pwm)[0]
        rows.append((f"{int(frac * 100)}% of peaks", P.orient_and_align(truth, fit.pwm), sim_, fit.gamma))
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(6.2, 1.9 * (len(rows) + 1)))
    P.plot_logo(truth, axes[0], "planted motif (ground truth)")
    for ax, (lab, p, s, g) in zip(axes[1:], rows):
        P.plot_logo(p, ax, f"recovered, motif in {lab}   (similarity {s:.2f}, γ̂ = {g:.2f})")
    fig.tight_layout()
    fig.savefig(out / "fig5_recovered_logos.png", dpi=170)
    plt.close(fig)

    # secondary motif by sequential discovery with masking
    sim = simulate_chipseq(1800, 18000, frac_a=0.45, frac_b=0.4, seed=202)
    pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
    neg = pool[gc_matched_sample(pos, pool, np.random.default_rng(0))]
    bg = MarkovBackground(2).fit(neg)
    f1, f2 = discover_motifs(pos, [18, 9], bg, X_ref=neg, seed=0)
    ta, tb = sim.motif_a.effective_pwm(), sim.motif_b.pwm
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 7.2))
    P.plot_logo(ta, axes[0], "planted motif A (45% of peaks)")
    P.plot_logo(P.orient_and_align(ta, f1.pwm), axes[1],
                f"found #1 (similarity {P.pwm_similarity(ta, f1.pwm)[0]:.2f}, γ̂={f1.gamma:.2f})")
    P.plot_logo(tb, axes[2], "planted motif B (40% of peaks, independent)")
    P.plot_logo(P.orient_and_align(tb, f2.pwm), axes[3],
                f"found #2 after masking #1 (similarity {P.pwm_similarity(tb, f2.pwm)[0]:.2f}, γ̂={f2.gamma:.2f})")
    fig.tight_layout()
    fig.savefig(out / "fig6_two_motifs.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--logos", action="store_true")
    a = ap.parse_args()
    res = Path(a.results)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(res / "raw_main.csv")
    wpath = res / "raw_weak.csv"
    dfw = pd.read_csv(wpath) if wpath.exists() else None
    fig_main(df, fig_dir)
    fig_recovery(df, fig_dir)
    fig_negatives(df, fig_dir)
    if dfw is not None:
        fig_weak(dfw, fig_dir)
    tables(df, dfw, res)
    if a.logos:
        logos(fig_dir)
    print(f"wrote figures to {fig_dir} and {res / 'summary_tables.md'}")


if __name__ == "__main__":
    main()
