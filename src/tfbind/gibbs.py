"""ZOOPS Gibbs sampler for de novo motif discovery (after Lawrence et al., Science 1993).

Model
-----
Each sequence contains zero or one site (ZOOPS), on either strand, at an unknown position.
A site of width w is drawn from a PWM; everything else from an order-k Markov background.
A fraction ``gamma`` of sequences contain a site, so the sampler copes with motifs that are
present in only a *minority* of peaks (indirect binding via co-factors), unlike one-per-
sequence (OOPS) samplers.

Sampler
-------
Collapsed Gibbs: for sequence i, remove its site from the counts, form the predictive PWM
from the remaining sites (Dirichlet prior centred on the background composition), then
sample {no site} U {every valid (strand, position)} in proportion to
``(1-gamma)`` and ``gamma / n_valid * likelihood_ratio``. Periodic *phase-shift* moves slide
the whole alignment by a few bases (the original Gibbs sampler's solution to getting stuck
in an off-by-k alignment). Several random restarts are polished with EM and the restart with
the highest ZOOPS log-likelihood-ratio is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .background import MarkovBackground
from .sitemodels import PWMSite, WindowSet, em_fit


@dataclass
class MotifFit:
    site: PWMSite
    gamma: float                 # estimated fraction of sequences with a site
    log_lik: float               # ZOOPS log-likelihood ratio vs. background (restart selection)
    p_site: np.ndarray           # (N,) posterior probability that a sequence has a site
    site_pos: np.ndarray         # (N,) forward-coordinate start of the best window
    site_strand: np.ndarray      # (N,) +1 / -1 orientation of the best window
    width: int
    restart_scores: list

    @property
    def pwm(self) -> np.ndarray:
        return self.site.pwm()


def _revcomp_kmer_index(k: int) -> np.ndarray:
    """rc[q] = index of the reverse complement of the k-mer with base-4 index q."""
    q = np.arange(4 ** k)
    digits = [(q // 4 ** (k - 1 - t)) % 4 for t in range(k)]
    rc = np.zeros_like(q)
    for t in range(k):
        rc = rc * 4 + (3 - digits[k - 1 - t])
    return rc


def _kmer_matrix(X: np.ndarray, k: int) -> np.ndarray:
    """(N, L-k+1) base-4 index of the forward k-mer starting at each position."""
    N, L = X.shape
    idx = np.zeros((N, L - k + 1), dtype=np.int64)
    for t in range(k):
        idx = idx * 4 + X[:, t: L - k + 1 + t]
    return idx


def seed_kmers(X: np.ndarray, X_ref: np.ndarray, k: int = 6, n_seeds: int = 4) -> list[int]:
    """Canonical k-mers most over-represented (by sequences-containing, binomial z-score) in
    ``X`` relative to the reference sequences, skipping near-duplicates of earlier picks."""
    rc = _revcomp_kmer_index(k)
    canon = np.minimum(np.arange(4 ** k), rc)

    def presence(Z):
        idx = canon[_kmer_matrix(Z, k)]
        M = np.zeros((len(Z), 4 ** k), dtype=bool)
        M[np.arange(len(Z))[:, None], idx] = True
        return M.sum(axis=0)

    obs, ref = presence(X), presence(X_ref)
    p = (ref + 1.0) / (len(X_ref) + 2.0)
    z = (obs - len(X) * p) / np.sqrt(len(X) * p * (1 - p))
    z[canon != np.arange(4 ** k)] = -np.inf
    digits = lambda q: [(q // 4 ** (k - 1 - t)) % 4 for t in range(k)]  # noqa: E731

    def related(a, b):
        da, db = np.array(digits(a)), np.array(digits(b))
        for other in (db, np.array(digits(int(rc[b])))):
            for s in range(-2, 3):
                if s >= 0:
                    x, y = da[s:], other[: k - s]
                else:
                    x, y = da[: k + s], other[-s:]
                if len(x) >= k - 2 and (x != y).sum() <= 1:
                    return True
        return False

    picks: list[int] = []
    for q in np.argsort(-z):
        if not np.isfinite(z[q]) or z[q] <= 0:
            break
        if any(related(int(q), p_) for p_ in picks):
            continue
        picks.append(int(q))
        if len(picks) == n_seeds:
            break
    return picks


def _seed_state(ws: WindowSet, q: int, k: int):
    """Initial site state: for every sequence containing seed k-mer ``q`` (either strand),
    a width-w window centred on the occurrence nearest the sequence centre."""
    rc = _revcomp_kmer_index(k)
    idx = _kmer_matrix(ws.X, k)                                    # (N, L-k+1)
    fwd, rev = idx == q, idx == rc[q]
    centre = (ws.L - k) / 2.0
    state = np.full(ws.N, -1, dtype=np.int64)
    cols = np.arange(idx.shape[1])
    for i in range(ws.N):
        best, best_d = None, 1e9
        for strand, hit in ((0, fwd[i]), (1, rev[i])):
            if hit.any():
                js = cols[hit]
                jj = js[np.argmin(np.abs(js - centre))]
                if abs(jj - centre) < best_d:
                    best, best_d = (strand, jj), abs(jj - centre)
        if best is not None:
            strand, jj = best
            start = int(np.clip(jj - (ws.w - k) // 2, 0, ws.nwin - 1))
            if ws.valid[i, strand, start]:
                state[i] = strand * ws.nwin + start
    return state


def _gibbs_once(ws: WindowSet, bg0, rng, n_sweeps, alpha, gamma_prior, init_frac,
                shift_every, max_shift, init_state=None):
    N, nwin, w = ws.N, ws.nwin, ws.w
    ga, gb = gamma_prior
    ar = np.arange(w)
    W, bg, valid = ws.W, ws.bg, ws.valid
    nvalid = valid.reshape(N, -1).sum(axis=1)

    state = np.full(N, -1, dtype=np.int64)          # flat index s*nwin + j, or -1 (no site)
    counts = np.zeros((w, 4))
    n_sites = 0
    if init_state is not None:
        starts = np.flatnonzero(init_state >= 0)
        state[starts] = init_state[starts]
    else:
        starts = np.flatnonzero(rng.random(N) < init_frac)
        for i in starts:
            cand = np.flatnonzero(valid[i].ravel())
            if len(cand):
                state[i] = rng.choice(cand)
    for i in np.flatnonzero(state >= 0):
        s, j = divmod(int(state[i]), nwin)
        counts[ar, W[i, s, j]] += 1
        n_sites += 1

    for sweep in range(n_sweeps):
        for i in rng.permutation(N):
            if nvalid[i] == 0:
                continue
            if state[i] >= 0:
                s, j = divmod(int(state[i]), nwin)
                counts[ar, W[i, s, j]] -= 1
                n_sites -= 1
            logt = np.log((counts + alpha * bg0) / (n_sites + alpha))
            lr = logt[ar, W[i]].sum(axis=-1) - bg[i]                 # (2, nwin)
            lr = np.where(valid[i], lr, -np.inf).ravel()
            gamma = (n_sites + ga) / (N - 1 + ga + gb)
            logits = np.concatenate([[np.log1p(-gamma)], np.log(gamma) - np.log(nvalid[i]) + lr])
            p = np.exp(logits - logits.max())
            k = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))
            k = min(k, len(p) - 1)
            if k == 0:
                state[i] = -1
            else:
                state[i] = k - 1
                s, j = divmod(k - 1, nwin)
                counts[ar, W[i, s, j]] += 1
                n_sites += 1

        if shift_every and (sweep + 1) % shift_every == 0 and n_sites > 10:
            state, counts = _phase_shift(ws, state, counts, bg0, alpha, rng, max_shift)
    return state, counts


def _phase_shift(ws: WindowSet, state, counts, bg0, alpha, rng, max_shift):
    """Slide the alignment by delta columns (reverse-strand sites move the other way in
    forward coordinates) with probability proportional to exp(objective)."""
    N, nwin, w = ws.N, ws.nwin, ws.w
    ar = np.arange(w)
    idx = np.flatnonzero(state >= 0)
    s = state[idx] // nwin
    j = state[idx] % nwin
    sign = np.where(s == 0, 1, -1)
    deltas, scores, cands = [], [], []
    for d in range(-max_shift, max_shift + 1):
        jj = j + d * sign
        if (jj < 0).any() or (jj >= nwin).any():
            continue
        if not ws.valid[idx, s, jj].all():
            continue
        win = ws.W[idx, s, jj]                                        # (n, w)
        c = np.stack([np.bincount(win[:, k], minlength=4) for k in range(w)]).astype(float)
        theta = (c + alpha * bg0) / (len(idx) + alpha)
        obj = (c * np.log(theta)).sum() - ws.bg[idx, s, jj].sum()
        deltas.append(d)
        scores.append(obj)
        cands.append((jj, c))
    if len(deltas) <= 1:
        return state, counts
    sc = np.array(scores)
    p = np.exp(sc - sc.max())
    k = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))
    jj, c = cands[min(k, len(cands) - 1)]
    new_state = state.copy()
    new_state[idx] = s * nwin + jj
    return new_state, c


def fit_motif(X: np.ndarray, width: int, bgmodel: MarkovBackground, *, n_restarts: int = 2,
              n_seed_restarts: int = 8, seed_k: int = 6, X_ref: np.ndarray | None = None,
              n_sweeps: int = 30, alpha: float = 1.0, init_frac: float = 0.5,
              shift_every: int = 2, max_shift: int = 6, em_iter: int = 20,
              mask: np.ndarray | None = None, seed: int = 0, verbose: bool = False) -> MotifFit:
    """De novo motif of the given ``width`` in the (N, L) integer sequences ``X``.

    Runs ``n_seed_restarts`` restarts initialised from the most over-represented
    ``seed_k``-mers (relative to ``X_ref``, or to sequences sampled from ``bgmodel`` if not
    given) and ``n_restarts`` random-initialised restarts; returns the restart with the
    highest ZOOPS log-likelihood ratio after EM polishing.

    For a motif in only a few percent of peaks the top few enriched k-mers can all miss it
    (in one simulated 5% run the first 4 seeds did and the 8th found it with a log-LR of 150
    vs. <= 56 for the rest), so the default proposes 8 seeds. If the best restart does not
    clearly beat the others, raise ``n_seed_restarts``.
    """
    rng = np.random.default_rng(seed)
    ws = WindowSet(X, width, bgmodel, mask)
    bg0 = bgmodel.base_probs()
    best: MotifFit | None = None
    scores = []
    inits: list = [None] * n_restarts
    if n_seed_restarts:
        ref = X_ref if X_ref is not None else bgmodel.sample(max(3 * len(X), 2000), X.shape[1], rng)
        for q in seed_kmers(X, ref, seed_k, n_seed_restarts):
            inits.insert(0, _seed_state(ws, q, seed_k))
    for r, init_state in enumerate(inits):
        state, counts = _gibbs_once(ws, bg0, rng, n_sweeps, alpha, (1.0, 1.0), init_frac,
                                    shift_every, max_shift, init_state=init_state)
        site = PWMSite(width, bg0, alpha)
        site.set_counts(counts)
        n_sites = max(int((state >= 0).sum()), 1)
        gamma0 = float(np.clip(n_sites / ws.N, 0.02, 0.98))
        gamma, ll, p_site, best_flat = em_fit(ws, site, gamma0, n_iter=em_iter)
        scores.append(ll)
        if verbose:
            print(f"  restart {r}: LLR={ll:.1f} gamma={gamma:.3f}")
        if best is None or ll > best.log_lik:
            s, j = best_flat // ws.nwin, best_flat % ws.nwin
            best = MotifFit(site, gamma, ll, p_site, j.astype(int), np.where(s == 0, 1, -1),
                            width, [])
    best.restart_scores = scores
    return best


def discover_motifs(X: np.ndarray, widths, bgmodel: MarkovBackground, *, p_cut: float = 0.5,
                    **kw) -> list[MotifFit]:
    """Sequentially find motifs of the given ``widths``; sites of each found motif are masked
    (windows overlapping them become invalid) before searching for the next."""
    mask = np.zeros(X.shape, dtype=bool)
    fits = []
    seed0 = kw.pop("seed", 0)
    for t, w in enumerate(widths):
        fit = fit_motif(X, w, bgmodel, mask=mask, seed=seed0 + t, **kw)
        fits.append(fit)
        for i in np.flatnonzero(fit.p_site >= p_cut):
            mask[i, fit.site_pos[i]: fit.site_pos[i] + w] = True
    return fits
