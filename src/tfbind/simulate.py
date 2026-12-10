"""Simulated ChIP-seq peaks with a known planted motif (ground truth for benchmarking).

Why simulate: real peaks have no ground truth, so you cannot tell whether a motif finder
*recovered* the binding site or just found something enriched. Here the planted site
positions, strands and the fraction of peaks that contain a site are all known, so motif
recovery and the "motif present in only a minority of peaks" regime (the indirect-binding
problem) can be measured directly.

Everything planted here is synthetic: the motifs are *not* real transcription-factor motifs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .seqio import revcomp

# ----------------------------------------------------------------------------- #
# Planted motifs
# ----------------------------------------------------------------------------- #
# Pattern language: UPPERCASE base = strongly conserved (p=0.85), lowercase base = weakly
# conserved (p=0.5), N = uninformative.
PATTERN_A = "nnGCCaCcTaGTGGCAnn"        # 18 bp, SynthMotif-A (primary)
PATTERN_B = "nTGAcTCAn"                 # 9 bp,  SynthMotif-B (secondary / co-factor-like)


def pwm_from_pattern(pattern: str, strong: float = 0.85, weak: float = 0.5) -> np.ndarray:
    rows = []
    for ch in pattern:
        row = np.full(4, 0.25)
        if ch.upper() != "N":
            p = strong if ch.isupper() else weak
            b = "ACGT".index(ch.upper())
            row = np.full(4, (1 - p) / 3)
            row[b] = p
        rows.append(row)
    return np.array(rows)


@dataclass
class PlantedMotif:
    """Product-of-columns motif, optionally with one dependent adjacent column pair.

    ``pair_pos=p`` replaces columns p and p+1 by a joint 4x4 distribution in which a
    fraction ``pair_strength`` of the mass sits on two dinucleotides (AT and GC), creating
    a statistical dependency between adjacent positions that no PWM can represent.
    """

    pwm: np.ndarray
    pair_pos: int | None = None
    pair_strength: float = 0.0
    name: str = "motif"
    _joint: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.pair_pos is not None:
            m1, m2 = np.full(4, 0.25), np.full(4, 0.25)
            indep = np.outer(m1, m2)
            spike = np.zeros((4, 4))
            spike[0, 3] = 0.5  # AT
            spike[2, 1] = 0.5  # GC
            self._joint = (1 - self.pair_strength) * indep + self.pair_strength * spike

    @property
    def width(self) -> int:
        return len(self.pwm)

    def effective_pwm(self) -> np.ndarray:
        """Per-column marginals, i.e. the best PWM approximation of this motif."""
        pwm = self.pwm.copy()
        if self._joint is not None:
            p = self.pair_pos
            pwm[p] = self._joint.sum(axis=1)
            pwm[p + 1] = self._joint.sum(axis=0)
        return pwm

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        cum = np.cumsum(self.pwm, axis=1)
        u = rng.random((n, self.width, 1))
        sites = (u > cum[None, :, :]).sum(axis=2).astype(np.uint8)
        if self._joint is not None:
            p = self.pair_pos
            flat = rng.choice(16, size=n, p=self._joint.ravel())
            sites[:, p] = flat // 4
            sites[:, p + 1] = flat % 4
        return np.minimum(sites, 3)


def make_motif_a(dependent: bool = False, pair_strength: float = 0.7, strong: float = 0.85,
                 weak: float = 0.5) -> PlantedMotif:
    """Primary planted motif. If ``dependent``, adjacent columns 7-8 are made statistically
    dependent. ``strong``/``weak`` set the consensus probability of upper/lower-case columns."""
    return PlantedMotif(pwm_from_pattern(PATTERN_A, strong, weak), pair_pos=7 if dependent else None,
                        pair_strength=pair_strength if dependent else 0.0, name="SynthMotif-A")


def make_motif_b() -> PlantedMotif:
    return PlantedMotif(pwm_from_pattern(PATTERN_B), name="SynthMotif-B")


# ----------------------------------------------------------------------------- #
# Background sequence generator
# ----------------------------------------------------------------------------- #
class BackgroundGenerator:
    """Order-2 Markov generator with per-sequence GC drawn from a Beta distribution and
    CpG depletion, so that background is heterogeneous like real genomic DNA."""

    def __init__(self, seed: int = 12345, cpg_depletion: float = 0.3):
        r = np.random.default_rng(seed)
        self.mult = np.exp(r.normal(0, 0.25, size=(16, 4)))  # fixed order-2 perturbation
        self.cpg = cpg_depletion

    def generate(self, n: int, length: int, gc_mean: float, gc_sd: float,
                 rng: np.random.Generator) -> np.ndarray:
        a = gc_mean * (gc_mean * (1 - gc_mean) / gc_sd ** 2 - 1)
        b = (1 - gc_mean) * (gc_mean * (1 - gc_mean) / gc_sd ** 2 - 1)
        gc = rng.beta(a, b, size=n)
        base = np.stack([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2], axis=1)  # A C G T
        X = np.zeros((n, length), dtype=np.uint8)
        ctx = rng.integers(0, 16, size=n)
        for t in range(length):
            p = base * self.mult[ctx]
            prev = ctx % 4
            p[:, 2] *= np.where(prev == 1, self.cpg, 1.0)  # C followed by G is depleted
            p /= p.sum(axis=1, keepdims=True)
            x = (rng.random((n, 1)) > np.cumsum(p, axis=1)).sum(axis=1).clip(0, 3)
            X[:, t] = x
            ctx = (ctx % 4) * 4 + x
        # Real DNA is strand-symmetric (a window is equally likely to be read on either
        # strand), so reverse-complement half of the sequences.
        flip = rng.random(n) < 0.5
        X[flip] = revcomp(X[flip])
        return X


# ----------------------------------------------------------------------------- #
# Dataset
# ----------------------------------------------------------------------------- #
@dataclass
class SimData:
    X: np.ndarray                 # (N, L) uint8
    y: np.ndarray                 # (N,) 1 = peak, 0 = background
    has_a: np.ndarray             # (N,) bool: contains primary motif
    pos_a: np.ndarray             # (N,) site start (forward coords), -1 if none
    strand_a: np.ndarray          # (N,) +1 / -1 / 0
    has_b: np.ndarray
    pos_b: np.ndarray
    motif_a: PlantedMotif
    motif_b: PlantedMotif | None


def _plant(X, rows, motif: PlantedMotif, centre: int, sd: float, rng, forbid=None):
    """Plant ``motif`` into ``rows`` of X; returns (pos, strand) arrays for those rows."""
    n, L, w = len(rows), X.shape[1], motif.width
    sites = motif.sample(n, rng)
    strand = rng.choice([1, -1], size=n)
    pos = np.full(n, -1, dtype=int)
    for i in range(n):
        for _ in range(50):
            p = int(np.clip(round(rng.normal(centre - w / 2, sd)), 0, L - w))
            # ``forbid`` holds (start, width) of an existing site that must not be overlapped
            if forbid is None or forbid[i][0] < 0 or (
                    p + w + 1 <= forbid[i][0] or p >= forbid[i][0] + forbid[i][1] + 1):
                pos[i] = p
                s = sites[i] if strand[i] == 1 else revcomp(sites[i])
                X[rows[i], p:p + w] = s
                break
    return pos, strand


def simulate_chipseq(
    n_pos: int,
    n_neg: int,
    *,
    length: int = 200,
    frac_a: float = 1.0,
    frac_b: float = 0.0,
    dependent: bool = False,
    pos_gc: float = 0.46,
    neg_gc: float = 0.41,
    gc_sd: float = 0.06,
    summit_sd: float = 25.0,
    strong: float = 0.85,
    weak: float = 0.5,
    seed: int = 0,
    generator: BackgroundGenerator | None = None,
) -> SimData:
    """Simulate ``n_pos`` peaks and ``n_neg`` background windows.

    A fraction ``frac_a`` of peaks contain motif A (positioned around the summit with
    s.d. ``summit_sd`` and random strand); ``frac_b`` contain motif B (independently).
    Peaks are slightly GC-richer than background (``pos_gc`` > ``neg_gc``) to mimic the
    GC confound present in real ChIP-seq, so methods need GC-matched negatives
    (see ``seqio.gc_matched_sample``).
    """
    rng = np.random.default_rng(seed)
    gen = generator or BackgroundGenerator()
    Xp = gen.generate(n_pos, length, pos_gc, gc_sd, rng)
    Xn = gen.generate(n_neg, length, neg_gc, gc_sd, rng)
    X = np.concatenate([Xp, Xn])
    y = np.concatenate([np.ones(n_pos, int), np.zeros(n_neg, int)])
    N = len(y)

    motif_a = make_motif_a(dependent=dependent, strong=strong, weak=weak)
    motif_b = make_motif_b() if frac_b > 0 else None
    has_a = np.zeros(N, bool)
    has_b = np.zeros(N, bool)
    pos_a = np.full(N, -1)
    pos_b = np.full(N, -1)
    strand_a = np.zeros(N, int)

    rows_a = np.flatnonzero(rng.random(n_pos) < frac_a)
    p, s = _plant(X, rows_a, motif_a, length / 2, summit_sd, rng)
    has_a[rows_a], pos_a[rows_a], strand_a[rows_a] = True, p, s  # A is always placed (no forbid)

    if motif_b is not None:
        rows_b = np.flatnonzero(rng.random(n_pos) < frac_b)
        forbid = [(pos_a[r], motif_a.width) for r in rows_b]  # B must not overlap an A site
        p, _ = _plant(X, rows_b, motif_b, length / 2, summit_sd * 1.6, rng, forbid=forbid)
        placed = p >= 0
        has_b[rows_b[placed]], pos_b[rows_b[placed]] = True, p[placed]

    return SimData(X, y, has_a, pos_a, strand_a, has_b, pos_b, motif_a, motif_b)


def split_sim(sim: SimData, test_frac: float = 0.5, seed: int = 0):
    """Random train/test split of a SimData, stratified by label. Returns (train, test)."""
    rng = np.random.default_rng(seed)
    idx_tr, idx_te = [], []
    for lab in (0, 1):
        idx = rng.permutation(np.flatnonzero(sim.y == lab))
        k = int(round(len(idx) * (1 - test_frac)))
        idx_tr.append(idx[:k])
        idx_te.append(idx[k:])
    return subset(sim, np.concatenate(idx_tr)), subset(sim, np.concatenate(idx_te))


def subset(sim: SimData, idx: np.ndarray) -> SimData:
    return SimData(sim.X[idx], sim.y[idx], sim.has_a[idx], sim.pos_a[idx], sim.strand_a[idx],
                   sim.has_b[idx], sim.pos_b[idx], sim.motif_a, sim.motif_b)
