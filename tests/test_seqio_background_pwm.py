import numpy as np
import pytest

from tfbind import pwm as P
from tfbind.background import MarkovBackground
from tfbind.seqio import (decode, drop_ambiguous, encode, encode_many, gc_content,
                          gc_matched_sample, one_hot, revcomp)


# ------------------------------------------------------------------ seqio
def test_encode_decode_roundtrip():
    assert decode(encode("ACGTNacgt")) == "ACGTNACGT"


def test_revcomp_known_and_involution():
    assert decode(revcomp(encode("AACGTN"))) == "NACGTT"
    x = np.random.default_rng(0).integers(0, 4, size=(5, 30)).astype(np.uint8)
    assert (revcomp(revcomp(x)) == x).all()


def test_encode_many_requires_equal_length():
    with pytest.raises(ValueError):
        encode_many(["ACGT", "ACG"])


def test_drop_ambiguous():
    X = np.array([[0, 1, 2], [0, 4, 2]], dtype=np.uint8)
    (Y,) = drop_ambiguous(X)
    assert Y.shape == (1, 3)


def test_one_hot_shape_and_complement_is_channel_flip():
    X = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    oh = one_hot(X)
    assert oh.shape == (1, 4, 4) and oh.sum() == 4
    # reverse complement of a one-hot = flip both channel and position axes
    assert (one_hot(revcomp(X)) == oh[:, ::-1, ::-1]).all()


def test_gc_matched_sample_matches_distribution():
    rng = np.random.default_rng(1)
    gen = np.random.default_rng(2)

    def seqs(n, gc):
        p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
        return gen.choice(4, size=(n, 100), p=p).astype(np.uint8)

    pos = np.concatenate([seqs(300, 0.35), seqs(300, 0.55)])
    pool = np.concatenate([seqs(3000, 0.35), seqs(3000, 0.45), seqs(3000, 0.55)])
    idx = gc_matched_sample(pos, pool, rng)
    assert abs(gc_content(pool[idx]).mean() - gc_content(pos).mean()) < 0.01
    assert abs(len(idx) - len(pos)) <= 25  # rounding per bin


# ------------------------------------------------------------------ background
def _toy(n=400, L=60, seed=0):
    return np.random.default_rng(seed).integers(0, 4, size=(n, L)).astype(np.uint8)


def test_markov_conditionals_normalised():
    bg = MarkovBackground(2, adaptive=False).fit(_toy())
    assert np.allclose(bg.cond.sum(axis=1), 1)
    assert np.isclose(bg.p0.sum(), 1)


def test_markov_symmetric_fit_is_strand_symmetric_in_composition():
    X = np.zeros((50, 40), dtype=np.uint8)  # all A
    bg = MarkovBackground(0, pseudocount=0.0, adaptive=False).fit(X, symmetric=True)
    assert np.isclose(bg.p0[0], 0.5) and np.isclose(bg.p0[3], 0.5)


@pytest.mark.parametrize("adaptive", [False, True])
def test_window_logprob_matches_brute_force(adaptive):
    X = _toy(n=20, L=40, seed=3)
    bg = MarkovBackground(2, adaptive=adaptive).fit(X)
    w = 7
    wl = bg.window_logprob(X, w)                       # (N, 2, nwin)
    lf, lr = bg.logprob_positions(X), bg.logprob_positions(revcomp(X))
    L = X.shape[1]
    for i in (0, 5, 19):
        for j in (0, 10, L - w):
            assert np.isclose(wl[i, 0, j], lf[i, j:j + w].sum())
            # reverse-strand window at forward start j = window L-w-j of the revcomp sequence
            assert np.isclose(wl[i, 1, j], lr[i, L - w - j: L - j].sum())


def test_adaptive_transition_probabilities_normalise_and_track_composition():
    X = _toy(n=30, L=50, seed=4)
    bg = MarkovBackground(2, adaptive=True).fit(X)
    p = bg.transition_probs(X)
    assert p.shape == (30, 48, 4) and np.allclose(p.sum(axis=2), 1)
    # a GC-rich sequence gets higher G/C transition probability than a GC-poor one
    rng = np.random.default_rng(0)
    rich = rng.choice(4, size=(20, 50), p=[0.1, 0.4, 0.4, 0.1]).astype(np.uint8)
    poor = rng.choice(4, size=(20, 50), p=[0.4, 0.1, 0.1, 0.4]).astype(np.uint8)
    gc_p = lambda Z: bg.transition_probs(Z)[:, :, [1, 2]].sum(axis=2).mean()  # noqa: E731
    assert gc_p(rich) > gc_p(poor) + 0.2


def test_markov_sample_reproduces_composition():
    X = np.random.default_rng(7).choice(4, size=(500, 80), p=[0.4, 0.1, 0.1, 0.4]).astype(np.uint8)
    bg = MarkovBackground(1, adaptive=False).fit(X, symmetric=False)
    S = bg.sample(1000, 80, np.random.default_rng(1))
    assert np.allclose(np.bincount(S.ravel(), minlength=4) / S.size, [0.4, 0.1, 0.1, 0.4], atol=0.02)


# ------------------------------------------------------------------ pwm
def test_information_content_extremes():
    assert np.allclose(P.information_content(np.full((3, 4), 0.25)), 0)
    assert np.allclose(P.information_content(np.eye(4)[:3]), 2.0)


def test_revcomp_pwm_involution_and_logic():
    m = P.normalize(np.random.default_rng(0).random((6, 4)))
    assert np.allclose(P.revcomp_pwm(P.revcomp_pwm(m)), m)
    a = np.zeros((1, 4)); a[0, 0] = 1                          # 'A' column
    assert P.revcomp_pwm(a)[0, 3] == 1                         # -> 'T'


def test_pwm_similarity_identity_shift_and_strand():
    rng = np.random.default_rng(0)
    m = rng.dirichlet(np.ones(4) * 0.3, size=14)
    assert np.isclose(P.pwm_similarity(m, m)[0], 1.0)
    s, off, strand = P.pwm_similarity(m, P.revcomp_pwm(m))
    assert np.isclose(s, 1.0) and strand == -1
    padded = np.vstack([np.full((2, 4), 0.25), m, np.full((2, 4), 0.25)])
    s, off, strand = P.pwm_similarity(padded, m)
    assert s > 0.98 and off == 2


def test_pwm_similarity_distinguishes_real_from_random():
    rng = np.random.default_rng(0)
    m = rng.dirichlet(np.ones(4) * 0.3, size=14)
    assert P.pwm_similarity(m, m)[0] > P.similarity_null(m, n=50) + 0.2


def test_orient_and_align_undoes_reverse_complement_and_shift():
    rng = np.random.default_rng(0)
    ref = rng.dirichlet(np.ones(4) * 0.3, size=12)
    learned = np.vstack([np.full((3, 4), 0.25), P.revcomp_pwm(ref)])      # rc + 3-col offset
    aligned = P.orient_and_align(ref, learned)
    assert aligned.shape == ref.shape and np.allclose(aligned, ref, atol=1e-9)


def test_read_jaspar(tmp_path):
    f = tmp_path / "m.jaspar"
    f.write_text(">MA0000.1 TEST\nA [ 10 0 0 ]\nC [ 0 10 0 ]\nG [ 0 0 10 ]\nT [ 0 0 0 ]\n")
    name, m = P.read_jaspar(f)
    assert m.shape == (3, 4) and P.consensus(m) == "ACG" and "TEST" in name


def test_logo_renders():
    import matplotlib
    matplotlib.use("Agg")
    ax = P.plot_logo(np.eye(4)[:3] * 0.9 + 0.025)
    assert ax is not None
