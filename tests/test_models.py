import numpy as np
import pytest

from tfbind.evaluate import classification_metrics
from tfbind.models import CNNModel, DinucModel, GCOnly, KmerLR, PWMModel
from tfbind.seqio import gc_matched_sample, revcomp
from tfbind.simulate import simulate_chipseq, split_sim


@pytest.fixture(scope="module")
def data():
    sim = simulate_chipseq(1200, 12000, frac_a=0.8, seed=21)
    train, test = split_sim(sim, 0.5, seed=0)
    rng = np.random.default_rng(0)

    def prep(s):
        pos, pool = np.flatnonzero(s.y == 1), np.flatnonzero(s.y == 0)
        neg = pool[gc_matched_sample(s.X[pos], s.X[pool], rng)]
        idx = np.concatenate([pos, neg])
        return s.X[pos], s.X[neg], s.X[idx], s.y[idx]

    return prep(train), prep(test)


def test_gc_only_is_at_chance_with_matched_negatives(data):
    (Xp, Xn, _, _), (_, _, Xte, yte) = data
    m = GCOnly().fit(Xp, Xn)
    assert abs(classification_metrics(yte, m.score(Xte))["auroc"] - 0.5) < 0.06


def test_kmer_lr_beats_chance(data):
    (Xp, Xn, _, _), (_, _, Xte, yte) = data
    assert classification_metrics(yte, KmerLR().fit(Xp, Xn).score(Xte))["auroc"] > 0.55


def test_pwm_model_approaches_ceiling_and_is_strand_invariant(data):
    (Xp, Xn, _, _), (_, _, Xte, yte) = data
    m = PWMModel(18, seed=0, n_restarts=1, n_seed_restarts=3, n_sweeps=15).fit(Xp, Xn)
    auc = classification_metrics(yte, m.score(Xte))["auroc"]
    assert auc > 0.85                               # ceiling is 0.5 + 0.8 / 2 = 0.90
    assert np.allclose(m.score(Xte[:50]), m.score(revcomp(Xte[:50])), atol=1e-6)


def test_dinuc_model_runs_from_pwm_solution_and_is_strand_invariant(data):
    (Xp, Xn, _, _), (_, _, Xte, yte) = data
    pm = PWMModel(18, seed=0, n_restarts=1, n_seed_restarts=3, n_sweeps=15).fit(Xp, Xn)
    dm = DinucModel(18, seed=0, em_iter=6).fit(Xp, Xn, pwm_model=pm)
    assert classification_metrics(yte, dm.score(Xte))["auroc"] > 0.85
    assert np.allclose(dm.score(Xte[:50]), dm.score(revcomp(Xte[:50])), atol=1e-6)


@pytest.mark.skipif(not CNNModel.available(), reason="PyTorch not installed")
def test_cnn_learns_and_is_reverse_complement_invariant(data):
    (Xp, Xn, _, _), (_, _, Xte, yte) = data
    m = CNNModel(epochs=15, seed=0).fit(Xp, Xn)
    assert classification_metrics(yte, m.score(Xte))["auroc"] > 0.8
    assert np.allclose(m.score(Xte[:50]), m.score(revcomp(Xte[:50])), atol=1e-4)
    filt = m.filter_pwms(Xp, top=2)
    assert len(filt) == 2 and filt[0][2].shape == (m.cfg["kernel"], 4)
