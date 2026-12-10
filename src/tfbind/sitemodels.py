"""Binding-site models and the window machinery shared by Gibbs sampling, EM and scoring.

A *site model* assigns a log-probability to a width-``w`` DNA window:

* ``PWMSite``   - independent columns (a position weight matrix).
* ``DinucSite`` - position-specific first-order Markov chain, i.e. P(x_k | x_{k-1}) per
  column, shrunk toward the PWM column marginals. It can represent dependencies between
  adjacent positions that a PWM cannot (cf. dinucleotide-correlation TF models,
  Siddharthan, PLoS ONE 2010).

Both are fitted by weighted counting, so the same EM / scoring code serves both.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import logsumexp

from .background import MarkovBackground


class WindowSet:
    """All width-``w`` windows of every sequence on both strands, plus background log-probs.

    Attributes
    ----------
    W     : (N, 2, nwin, w) uint8. W[i, 0, j] is X[i, j:j+w]; W[i, 1, j] is its reverse
            complement (the site as seen from the opposite strand). Both are indexed by the
            *forward* start coordinate j.
    bg    : (N, 2, nwin) background log-probability of each window.
    valid : (N, 2, nwin) bool; False for windows overlapping a masked position.
    """

    def __init__(self, X: np.ndarray, width: int, bgmodel: MarkovBackground,
                 mask: np.ndarray | None = None):
        if (X >= 4).any():
            raise ValueError("sequences contain N; call seqio.drop_ambiguous first")
        self.X, self.w = X, width
        self.N, self.L = X.shape
        self.nwin = self.L - width + 1
        fwd = sliding_window_view(X, width, axis=1)                    # (N, nwin, w) view
        rev = (3 - fwd[..., ::-1]).astype(np.uint8)
        self.W = np.stack([fwd, rev], axis=1)
        self.bg = bgmodel.window_logprob(X, width)
        if mask is None:
            self.valid = np.ones((self.N, 2, self.nwin), dtype=bool)
        else:
            cm = np.concatenate([np.zeros((self.N, 1)), np.cumsum(mask, axis=1)], axis=1)
            ok = (cm[:, width:] - cm[:, :-width]) == 0                  # (N, nwin)
            self.valid = np.broadcast_to(ok[:, None, :], (self.N, 2, self.nwin)).copy()


class PWMSite:
    kind = "pwm"

    def __init__(self, width: int, bg0: np.ndarray, alpha: float = 1.0):
        self.w, self.bg0, self.alpha = width, np.asarray(bg0), alpha
        self.reset_stats()
        self.logtheta = np.log(np.tile(self.bg0, (width, 1)))

    # --- statistics / parameters -------------------------------------------------
    def reset_stats(self):
        self.counts = np.zeros((self.w, 4))

    def add_stats(self, W: np.ndarray, weights: np.ndarray):
        for k in range(self.w):
            self.counts[k] += np.bincount(W[:, k], weights=weights, minlength=4)[:4]

    def finalize(self):
        n = self.counts.sum(axis=1, keepdims=True)
        self.theta = (self.counts + self.alpha * self.bg0) / (n + self.alpha)
        self.logtheta = np.log(self.theta)

    def set_counts(self, counts: np.ndarray):
        self.counts = counts.copy()
        self.finalize()

    # --- scoring -----------------------------------------------------------------
    def logp(self, W: np.ndarray) -> np.ndarray:
        return self.logtheta[np.arange(self.w), W].sum(axis=-1)

    def pwm(self) -> np.ndarray:
        return self.theta.copy()

    def n_params(self) -> int:
        return 3 * self.w


class DinucSite:
    kind = "dinuc"

    def __init__(self, width: int, bg0: np.ndarray, alpha: float = 1.0, beta: float = 4.0):
        """``beta`` is the shrinkage strength toward the column marginals: with few
        observations of a context, P(x_k | x_{k-1}) falls back on the PWM column."""
        self.w, self.bg0, self.alpha, self.beta = width, np.asarray(bg0), alpha, beta
        self.reset_stats()
        self.theta = np.tile(self.bg0, (width, 1))
        self.lt0 = np.log(self.bg0)
        self.logcond = np.log(np.tile(self.bg0, (width - 1, 4, 1)))

    def reset_stats(self):
        self.c0 = np.zeros(4)
        self.ck = np.zeros((self.w - 1, 4, 4))
        self.marg = np.zeros((self.w, 4))

    def add_stats(self, W: np.ndarray, weights: np.ndarray):
        self.c0 += np.bincount(W[:, 0], weights=weights, minlength=4)[:4]
        for k in range(self.w):
            self.marg[k] += np.bincount(W[:, k], weights=weights, minlength=4)[:4]
        for k in range(1, self.w):
            idx = W[:, k - 1].astype(np.int64) * 4 + W[:, k]
            self.ck[k - 1] += np.bincount(idx, weights=weights, minlength=16)[:16].reshape(4, 4)

    def finalize(self):
        n = self.marg.sum(axis=1, keepdims=True)
        self.theta = (self.marg + self.alpha * self.bg0) / (n + self.alpha)  # column marginals
        self.lt0 = np.log(self.theta[0])
        prior = self.theta[1:, None, :]                                      # (w-1, 1, 4)
        cond = (self.ck + self.beta * prior) / (self.ck.sum(axis=2, keepdims=True) + self.beta)
        self.logcond = np.log(cond)

    def logp(self, W: np.ndarray) -> np.ndarray:
        k = np.arange(self.w - 1)
        return self.lt0[W[..., 0]] + self.logcond[k, W[..., :-1], W[..., 1:]].sum(axis=-1)

    def pwm(self) -> np.ndarray:
        return self.theta.copy()

    def n_params(self) -> int:
        return 3 + 12 * (self.w - 1)


# --------------------------------------------------------------------------- #
# EM under a ZOOPS (zero-or-one occurrence per sequence) model
# --------------------------------------------------------------------------- #
def window_log_ratios(ws: WindowSet, site, rows=slice(None)) -> np.ndarray:
    """log [P(window | site model) / P(window | background)], -inf where invalid."""
    lr = site.logp(ws.W[rows]) - ws.bg[rows]
    return np.where(ws.valid[rows], lr, -np.inf)


def sequence_scores(ws: WindowSet, site, chunk: int = 256) -> np.ndarray:
    """Per-sequence log of the mean likelihood ratio over valid windows (both strands).

    log mean_j r_ij: the log-likelihood ratio of "one site at a uniformly random position"
    versus background. Ranking sequences by this equals ranking by the ZOOPS posterior.
    """
    out = np.empty(ws.N)
    for a in range(0, ws.N, chunk):
        sl = slice(a, min(a + chunk, ws.N))
        lr = window_log_ratios(ws, site, sl).reshape(sl.stop - sl.start, -1)
        nv = ws.valid[sl].reshape(sl.stop - sl.start, -1).sum(axis=1)
        out[sl] = logsumexp(lr, axis=1) - np.log(np.maximum(nv, 1))
    return out


def em_step(ws: WindowSet, site_e, gamma: float, site_m, gamma_prior=(1.0, 1.0),
            chunk: int = 256):
    """One EM iteration. E-step uses ``site_e``; sufficient statistics go into ``site_m``.

    Returns (new_gamma, log_likelihood_ratio_total, p_site (N,), best_flat_window (N,)).
    ``site_m.finalize()`` is called, so ``site_m`` holds the updated parameters.
    """
    site_m.reset_stats()
    p_site = np.empty(ws.N)
    best = np.empty(ws.N, dtype=np.int64)
    ll = 0.0
    flat_w = ws.W.reshape(ws.N, 2 * ws.nwin, ws.w)
    for a in range(0, ws.N, chunk):
        b = min(a + chunk, ws.N)
        lr = window_log_ratios(ws, site_e, slice(a, b)).reshape(b - a, -1)
        nv = ws.valid[a:b].reshape(b - a, -1).sum(axis=1)
        lse = logsumexp(lr, axis=1)
        lm = lse - np.log(np.maximum(nv, 1))
        la, lb = np.log(gamma) + lm, np.log(1 - gamma)
        logz = np.logaddexp(la, lb)
        ps = np.exp(la - logz)
        post = np.exp(lr - lse[:, None]) * ps[:, None]                    # (c, 2*nwin)
        ll += logz.sum()
        p_site[a:b] = ps
        best[a:b] = np.argmax(lr, axis=1)
        rows, cols = np.nonzero(post > 1e-6)
        site_m.add_stats(flat_w[a:b][rows, cols], post[rows, cols])
    site_m.finalize()
    g = (p_site.sum() + gamma_prior[0]) / (ws.N + gamma_prior[0] + gamma_prior[1])
    return float(np.clip(g, 1e-4, 1 - 1e-4)), float(ll), p_site, best


def em_fit(ws: WindowSet, site, gamma: float, n_iter: int = 15, tol: float = 1e-3):
    ll_prev = -np.inf
    for _ in range(n_iter):
        gamma, ll, p_site, best = em_step(ws, site, gamma, site)
        if abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    # final E-step quantities under the converged parameters
    gamma2, ll, p_site, best = em_step(ws, site, gamma, _Scratch(site))
    return gamma, ll, p_site, best


class _Scratch:
    """A throw-away statistics sink with the interface of a site model."""

    def __init__(self, like):
        self._like = like

    def reset_stats(self):
        pass

    def add_stats(self, W, weights):
        pass

    def finalize(self):
        pass
