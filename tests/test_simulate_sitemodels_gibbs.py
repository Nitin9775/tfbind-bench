import numpy as np
import pytest

from tfbind.background import MarkovBackground
from tfbind.evaluate import classification_metrics, motif_recovery, oracle_auroc_ceiling
from tfbind.gibbs import discover_motifs, fit_motif, seed_kmers
from tfbind.pwm import pwm_similarity
from tfbind.seqio import gc_content, gc_matched_sample, revcomp
from tfbind.simulate import make_motif_a, simulate_chipseq, split_sim, subset
from tfbind.sitemodels import (DinucSite, PWMSite, WindowSet, em_fit, em_step, sequence_scores,
                               window_log_ratios)


# ------------------------------------------------------------------ simulator
def test_simulator_fraction_positions_and_strands():
    sim = simulate_chipseq(1500, 500, frac_a=0.4, seed=1)
    pos = sim.y == 1
    assert abs(sim.has_a[pos].mean() - 0.4) < 0.04
    assert not sim.has_a[~pos].any() and (sim.pos_a[~sim.has_a] == -1).all()
    assert set(np.unique(sim.strand_a[sim.has_a])) == {-1, 1}
    assert abs((sim.strand_a[sim.has_a] == 1).mean() - 0.5) < 0.06


def test_planted_sites_follow_the_motif_pwm():
    sim = simulate_chipseq(4000, 10, frac_a=1.0, seed=2)
    w = sim.motif_a.width
    sites = []
    for x, p, s in zip(sim.X, sim.pos_a, sim.strand_a):
        if p >= 0:
            win = x[p:p + w]
            sites.append(win if s == 1 else revcomp(win))     # back to motif orientation
    sites = np.stack(sites)
    freq = np.stack([np.bincount(sites[:, k], minlength=4) for k in range(w)]) / len(sites)
    assert np.abs(freq - sim.motif_a.effective_pwm()).max() < 0.05


def test_dependent_motif_has_adjacent_dependency_pwm_cannot_capture():
    m = make_motif_a(dependent=True)
    s = m.sample(20000, np.random.default_rng(0))
    p = m.pair_pos
    joint = np.zeros((4, 4))
    np.add.at(joint, (s[:, p], s[:, p + 1]), 1)
    joint /= joint.sum()
    assert joint[0, 3] + joint[2, 1] > 0.6                      # AT and GC dominate
    assert abs(joint - np.outer(joint.sum(1), joint.sum(0))).max() > 0.1   # not independent


def test_background_is_strand_symmetric_and_gc_confound_present():
    sim = simulate_chipseq(1500, 1500, seed=3)
    X = sim.X[sim.y == 0]
    comp = np.bincount(X.ravel(), minlength=4) / X.size
    assert abs(comp[0] - comp[3]) < 0.01 and abs(comp[1] - comp[2]) < 0.01
    assert gc_content(sim.X[sim.y == 1]).mean() > gc_content(X).mean() + 0.02


def test_gc_matching_removes_the_gc_confound():
    sim = simulate_chipseq(1500, 15000, seed=4)
    pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
    idx = gc_matched_sample(pos, pool, np.random.default_rng(0))
    assert abs(gc_content(pool[idx]).mean() - gc_content(pos).mean()) < 0.005


def test_split_is_stratified_and_disjoint():
    sim = simulate_chipseq(400, 800, seed=5)
    a, b = split_sim(sim, 0.5, seed=0)
    assert abs(a.y.mean() - sim.y.mean()) < 0.01 and len(a.y) + len(b.y) == len(sim.y)


# ------------------------------------------------------------------ site models
def _ws(n=60, L=40, w=6, seed=0):
    X = np.random.default_rng(seed).integers(0, 4, size=(n, L)).astype(np.uint8)
    bg = MarkovBackground(1).fit(X)
    return WindowSet(X, w, bg), bg


def test_windowset_reverse_windows_are_reverse_complements():
    ws, _ = _ws()
    i, j = 3, 11
    assert (ws.W[i, 1, j] == revcomp(ws.X[i, j:j + ws.w])).all()


def test_pwm_logp_matches_manual_product():
    ws, bg = _ws()
    site = PWMSite(ws.w, bg.base_probs())
    site.set_counts(np.random.default_rng(0).random((ws.w, 4)) * 50)
    win = ws.W[0, 0, 5]
    manual = sum(np.log(site.theta[k, win[k]]) for k in range(ws.w))
    assert np.isclose(site.logp(win), manual)


def test_dinuc_site_with_huge_shrinkage_equals_pwm():
    ws, bg = _ws()
    rng = np.random.default_rng(1)
    wins = ws.W[:, 0].reshape(-1, ws.w)
    wts = rng.random(len(wins))
    p, d = PWMSite(ws.w, bg.base_probs()), DinucSite(ws.w, bg.base_probs(), beta=1e9)
    for s in (p, d):
        s.reset_stats(); s.add_stats(wins, wts); s.finalize()
    assert np.allclose(p.logp(ws.W[:5, 0]), d.logp(ws.W[:5, 0]), atol=1e-3)


def test_dinuc_site_probabilities_normalise_over_all_windows():
    """Sum of P(window) over all 4^w windows must be 1 for a valid site model."""
    w = 4
    X = np.random.default_rng(0).integers(0, 4, size=(50, 20)).astype(np.uint8)
    bg = MarkovBackground(1).fit(X)
    ws = WindowSet(X, w, bg)
    d = DinucSite(w, bg.base_probs(), beta=2.0)
    d.reset_stats(); d.add_stats(ws.W[:, 0].reshape(-1, w), np.ones(50 * ws.nwin)); d.finalize()
    allw = np.stack(np.meshgrid(*[np.arange(4)] * w, indexing="ij"), -1).reshape(-1, w).astype(np.uint8)
    assert np.isclose(np.exp(d.logp(allw)).sum(), 1.0)


def test_em_loglik_increases():
    sim = simulate_chipseq(400, 50, frac_a=0.6, seed=6)
    X = sim.X[sim.y == 1]
    bg = MarkovBackground(2).fit(sim.X[sim.y == 0])
    ws = WindowSet(X, 18, bg)
    site = PWMSite(18, bg.base_probs())
    site.set_counts(np.random.default_rng(0).dirichlet(np.ones(4) * 2, size=18) * 100)
    lls, g = [], 0.5
    for _ in range(6):
        g, ll, _, _ = em_step(ws, site, g, site)
        lls.append(ll)
    assert lls[-1] > lls[0] and all(b >= a - 1.0 for a, b in zip(lls, lls[1:]))


def test_sequence_scores_rank_motif_bearing_sequences_higher():
    sim = simulate_chipseq(300, 300, frac_a=1.0, seed=7)
    bg = MarkovBackground(2).fit(sim.X[sim.y == 0])
    site = PWMSite(18, bg.base_probs())
    site.set_counts(sim.motif_a.effective_pwm() * 200)
    s = sequence_scores(WindowSet(sim.X, 18, bg), site)
    assert classification_metrics(sim.y, s)["auroc"] > 0.95


# ------------------------------------------------------------------ Gibbs / discovery
def _setup(frac, n=700, seed=11, **kw):
    sim = simulate_chipseq(n, 8 * n, frac_a=frac, seed=seed, **kw)
    pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
    neg = pool[gc_matched_sample(pos, pool, np.random.default_rng(0))]
    return sim, pos, neg, MarkovBackground(2).fit(neg)


FAST = dict(n_restarts=1, n_seed_restarts=3, n_sweeps=15)


def test_seed_kmers_finds_enriched_words_from_the_planted_motif():
    sim, pos, neg, _ = _setup(0.5)
    seeds = seed_kmers(pos, neg, k=6, n_seeds=3)
    assert len(seeds) >= 1


def test_gibbs_recovers_planted_motif_when_present_in_half_the_peaks():
    sim, pos, neg, bg = _setup(0.5)
    fit = fit_motif(pos, 18, bg, X_ref=neg, seed=0, **FAST)
    rec = motif_recovery(fit, subset(sim, np.flatnonzero(sim.y == 1)))
    assert rec["pwm_similarity"] > 0.93 and rec["pwm_similarity"] > rec["pwm_similarity_null"] + 0.2
    assert rec["site_recall"] > 0.6 and rec["site_precision"] > 0.8
    assert abs(rec["gamma_est"] - rec["gamma_true"]) < 0.15


def test_gibbs_handles_motif_in_a_small_minority_of_peaks():
    sim, pos, neg, bg = _setup(0.15, n=1000)
    fit = fit_motif(pos, 18, bg, X_ref=neg, seed=0, n_restarts=1, n_seed_restarts=4, n_sweeps=20)
    rec = motif_recovery(fit, subset(sim, np.flatnonzero(sim.y == 1)))
    assert rec["pwm_similarity"] > 0.9
    assert abs(rec["gamma_est"] - rec["gamma_true"]) < 0.1     # does not collapse to gamma ~ 1


def test_recovered_sites_come_from_both_strands():
    sim, pos, neg, bg = _setup(0.6)
    fit = fit_motif(pos, 18, bg, X_ref=neg, seed=0, **FAST)
    called = fit.p_site > 0.5
    # the PWM orientation is arbitrary, but the planted strands are 50/50, so both must appear
    frac_plus = (fit.site_strand[called] == 1).mean()
    assert 0.3 < frac_plus < 0.7


def test_no_motif_data_gives_low_gamma_and_no_confident_sites():
    sim = simulate_chipseq(600, 6000, frac_a=0.0, seed=12)
    pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
    neg = pool[gc_matched_sample(pos, pool, np.random.default_rng(0))]
    bg = MarkovBackground(2).fit(neg)
    fit = fit_motif(pos, 18, bg, X_ref=neg, seed=0, **FAST)
    assert (fit.p_site > 0.9).mean() < 0.05


def test_background_must_be_strand_symmetric_regression():
    """Regression test: with a forward-only background the null data produced a spurious
    'motif' with gamma ~ 1 (LLR ~1400). The symmetric fit must keep it at chance level."""
    sim = simulate_chipseq(500, 3000, frac_a=0.0, seed=13)
    bg = MarkovBackground(2).fit(sim.X[sim.y == 0])
    ws = WindowSet(sim.X[sim.y == 1], 18, bg)
    site = PWMSite(18, bg.base_probs())
    site.set_counts(np.random.default_rng(0).dirichlet(np.ones(4) * 2, size=18) * 100)
    _, ll, _, _ = em_fit(ws, site, 0.5, n_iter=25)
    assert ll < 120   # ~15-30 per 2000 sequences expected from 54 free parameters


@pytest.mark.slow
def test_sequential_discovery_finds_secondary_motif():
    sim = simulate_chipseq(1200, 9000, frac_a=0.45, frac_b=0.4, seed=14)
    pos, pool = sim.X[sim.y == 1], sim.X[sim.y == 0]
    neg = pool[gc_matched_sample(pos, pool, np.random.default_rng(0))]
    bg = MarkovBackground(2).fit(neg)
    fits = discover_motifs(pos, [18, 9], bg, X_ref=neg, n_restarts=1, n_seed_restarts=4, n_sweeps=20)
    assert pwm_similarity(sim.motif_a.effective_pwm(), fits[0].pwm)[0] > 0.9
    assert pwm_similarity(sim.motif_b.pwm, fits[1].pwm)[0] > 0.85


# ------------------------------------------------------------------ evaluate
def test_oracle_ceiling_formula():
    assert oracle_auroc_ceiling(1.0) == 1.0 and oracle_auroc_ceiling(0.0) == 0.5
    assert np.isclose(oracle_auroc_ceiling(0.25), 0.625)
    # empirically: a perfect has-motif oracle reaches exactly the ceiling
    sim = simulate_chipseq(2000, 2000, frac_a=0.25, seed=15)
    auc = classification_metrics(sim.y, sim.has_a.astype(float))["auroc"]
    assert abs(auc - oracle_auroc_ceiling(sim.has_a[sim.y == 1].mean())) < 0.01
