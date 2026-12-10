"""Metrics: classification performance and motif-recovery against planted ground truth."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .pwm import pwm_similarity, similarity_null
from .simulate import SimData


def classification_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {"auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score))}


def oracle_auroc_ceiling(frac_with_motif: float) -> float:
    """Best achievable AUROC when only a fraction of peaks carry the motif.

    A perfect detector scores motif-bearing peaks above everything and cannot separate the
    remaining peaks from background (ties -> 0.5), so AUROC = frac + (1 - frac) / 2.
    """
    return frac_with_motif + (1.0 - frac_with_motif) / 2.0


def motif_recovery(fit, sim_pos: SimData, tol: int = 3, p_cut: float = 0.5) -> dict:
    """How well a ``MotifFit`` recovered the planted primary motif in positive peaks.

    * pwm_similarity   : best-alignment similarity to the planted PWM (marginals), vs. ``null``.
    * site_recall      : fraction of true sites found (called with p>=p_cut, centre within tol bp).
    * site_precision   : fraction of called sites that are true sites.
    * gamma_est/true   : estimated vs. actual fraction of peaks containing the motif.
    * seq_auroc        : AUROC of p_site for 'has motif' among peaks.
    """
    truth = sim_pos.motif_a.effective_pwm()
    sim_, off, strand = pwm_similarity(truth, fit.pwm)
    called = fit.p_site >= p_cut
    c_true = sim_pos.pos_a + sim_pos.motif_a.width / 2.0
    c_pred = fit.site_pos + fit.width / 2.0
    hit = called & sim_pos.has_a & (np.abs(c_true - c_pred) <= tol)
    n_true = int(sim_pos.has_a.sum())
    out = {
        "pwm_similarity": sim_,
        "pwm_similarity_null": similarity_null(truth, n=100),
        "site_recall": hit.sum() / max(n_true, 1),
        "site_precision": hit.sum() / max(int(called.sum()), 1),
        "gamma_est": float(fit.gamma),
        "gamma_true": float(sim_pos.has_a.mean()),
    }
    out["seq_auroc"] = (float(roc_auc_score(sim_pos.has_a, fit.p_site))
                        if 0 < sim_pos.has_a.sum() < len(sim_pos.has_a) else float("nan"))
    return out


def paired_bootstrap_ci(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                        n_boot: int = 500, seed: int = 0, metric: str = "auroc"):
    """95% bootstrap CI for metric(A) - metric(B) on the *same* test examples.

    Resamples test examples with replacement and recomputes both models' metric on each
    resample, so shared test-set noise cancels. If the interval excludes 0, the difference
    is unlikely to be test-set noise. Returns (mean_diff, lo, hi).
    """
    fn = roc_auc_score if metric == "auroc" else average_precision_score
    rng = np.random.default_rng(seed)
    n, diffs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(fn(y[idx], score_a[idx]) - fn(y[idx], score_b[idx]))
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
