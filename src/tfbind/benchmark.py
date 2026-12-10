"""One benchmark run: simulate -> split -> GC-matched negatives -> fit all models -> evaluate."""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .evaluate import classification_metrics, motif_recovery, oracle_auroc_ceiling
from .models import CNNModel, DinucModel, GCOnly, KmerLR, PWMModel
from .pwm import pwm_similarity
from .seqio import gc_matched_sample
from .simulate import simulate_chipseq, split_sim, subset

ALL_MODELS = ("gc", "kmer", "pwm", "dinuc", "cnn")


def _matched(sim, rng):
    """(positive idx, GC-matched negative idx, whole negative pool idx) within a SimData."""
    pos_idx = np.flatnonzero(sim.y == 1)
    pool_idx = np.flatnonzero(sim.y == 0)
    neg_sel = gc_matched_sample(sim.X[pos_idx], sim.X[pool_idx], rng)
    return pos_idx, pool_idx[neg_sel], pool_idx


def run_one(frac: float, dependent: bool, seed: int, *, n_pos: int = 1500, pool_mult: int = 10,
            width: int = 18, strong: float = 0.85, weak: float = 0.5,
            models: tuple = ALL_MODELS, verbose: bool = False) -> list[dict]:
    """Run one experiment; returns one dict per model.

    Columns (all on held-out test peaks vs. GC-matched held-out background, 1:1):
      auroc, auprc           overall classification performance
      auroc_motif_peaks      AUROC restricted to peaks that truly contain the planted motif
                             (removes the unavoidable misses; does not saturate at the ceiling)
      within_auroc           AUROC separating motif-bearing from motif-free *peaks* (positives only)
      auroc_unmatched_neg    AUROC if negatives are random (GC-unmatched): exposes GC leakage
      ceiling                best possible overall AUROC for this fraction of motif-bearing peaks
    """
    t0 = time.time()
    rng = np.random.default_rng(seed + 17)
    sim = simulate_chipseq(2 * n_pos, 2 * n_pos * pool_mult, frac_a=frac, dependent=dependent,
                           strong=strong, weak=weak, seed=seed)
    train, test = split_sim(sim, 0.5, seed=seed)

    tr_pos, tr_neg, tr_pool = _matched(train, rng)
    te_pos, te_neg, te_pool = _matched(test, rng)
    Xp, Xn = train.X[tr_pos], train.X[tr_neg]
    te_idx = np.concatenate([te_pos, te_neg])
    Xte, yte = test.X[te_idx], test.y[te_idx]
    has_te = np.concatenate([test.has_a[te_pos], np.zeros(len(te_neg), bool)])
    # control sets with random (GC-unmatched) negatives
    un_tr = rng.choice(tr_pool, size=len(tr_pos), replace=False)
    un_te = rng.choice(te_pool, size=len(te_pos), replace=False)
    Xun = test.X[np.concatenate([te_pos, un_te])]
    yun = np.r_[np.ones(len(te_pos)), np.zeros(len(un_te))]

    base = dict(frac=frac, dependent=dependent, seed=seed, strong=strong,
                ceiling=oracle_auroc_ceiling(float(test.has_a[te_pos].mean())))
    rows = []

    def add(name, model, **extra):
        s = model.score(Xte)
        r = dict(base, model=name, **classification_metrics(yte, s), **extra)
        keep = has_te | (yte == 0)
        r["auroc_motif_peaks"] = float(roc_auc_score(yte[keep], s[keep]))
        npos = len(te_pos)
        hp = has_te[:npos]
        r["within_auroc"] = float(roc_auc_score(hp, s[:npos])) if 0 < hp.sum() < npos else np.nan
        r["auroc_unmatched_neg"] = classification_metrics(yun, model.score(Xun))["auroc"]
        rows.append(r)

    if "gc" in models:
        add("GC only (matched negs)", GCOnly().fit(Xp, Xn))
        # confound control: trained and tested with random negatives
        g2 = GCOnly().fit(train.X[tr_pos], train.X[un_tr])
        rows.append(dict(base, model="GC only (unmatched negs)",
                         **classification_metrics(yun, g2.score(Xun)),
                         auroc_unmatched_neg=classification_metrics(yun, g2.score(Xun))["auroc"]))
    if "kmer" in models:
        add("6-mer LR", KmerLR().fit(Xp, Xn))
    pm = None
    if "pwm" in models or "dinuc" in models:
        pm = PWMModel(width, seed=seed).fit(Xp, Xn)
        rec = motif_recovery(pm.fit_, subset(train, tr_pos))
        add("PWM (Gibbs)", pm, **rec)
    if "dinuc" in models:
        dm = DinucModel(width, seed=seed).fit(Xp, Xn, pwm_model=pm)
        add("Dinucleotide (EM)", dm, gamma_est=float(dm.gamma))
    if "cnn" in models and CNNModel.available():
        cn = CNNModel(seed=seed).fit(Xp, Xn)
        truth = sim.motif_a.effective_pwm()
        filt = cn.filter_pwms(Xp[train.has_a[tr_pos]], top=3)
        best = max(pwm_similarity(truth, p)[0] for _, _, p in filt)
        add("CNN", cn, pwm_similarity=best, epochs=cn.epochs_run)

    # oracle: knows which test peaks carry the motif -> shows the ceiling for this fraction
    r = dict(base, model="Oracle", auroc=float(roc_auc_score(yte, has_te.astype(float))))
    rows.append(r)
    for r in rows:
        r["seconds"] = time.time() - t0
    if verbose:
        for r in rows:
            print(f"  {r['model']:24s} AUROC={r['auroc']:.3f}")
    return rows
