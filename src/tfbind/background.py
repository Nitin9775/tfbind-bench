"""Order-k Markov background model for DNA, used as the null in all site-likelihood ratios."""

from __future__ import annotations

import numpy as np

from .seqio import revcomp


class MarkovBackground:
    """Order-``order`` Markov chain over A,C,G,T.

    The first ``order`` positions of a sequence use the zero-order composition, so
    ``logprob_positions`` returns a full ``(N, L)`` array whose row sums are sequence
    log-probabilities. Window log-probabilities then come from cumulative sums.
    """

    def __init__(self, order: int = 2, pseudocount: float = 1.0, adaptive: bool = True,
                 local_strength: float = 10.0):
        """``adaptive=True`` rescales each sequence's transition probabilities by its own
        base composition relative to the global one (``local_strength`` = pseudo-count weight
        of the global composition). Without this, sequence-to-sequence GC variation is
        unmodelled and any weak, low-information 'motif' can win by soaking it up.

        Note this is a plug-in (empirical-Bayes) background: the composition is estimated from
        the sequence being scored. P(next base | context) is properly normalised, but the model
        is not a normalised distribution over whole sequences. That is fine for likelihood
        ratios between windows of the same sequence, which is all this package uses it for."""
        self.order = order
        self.pseudocount = pseudocount
        self.adaptive = adaptive
        self.local_strength = local_strength
        self.p0 = np.full(4, 0.25)
        self.cond = None  # (4**order, 4)

    def fit(self, X: np.ndarray, symmetric: bool = True) -> "MarkovBackground":
        """Fit on ``X``; with ``symmetric=True`` (default) also on its reverse complement so the
        model is strand-symmetric, as real double-stranded DNA is. Needed because every window
        is scored on both strands."""
        if symmetric:
            X = np.concatenate([X, revcomp(X)])
        counts0 = np.bincount(X.ravel(), minlength=5)[:4] + self.pseudocount
        self.p0 = counts0 / counts0.sum()
        k = self.order
        if k == 0:
            self.cond = np.tile(self.p0, (1, 1))
            return self
        ctx = self._context(X)  # (N, L-k)
        nxt = X[:, k:].astype(np.int64)
        idx = (ctx * 4 + nxt).ravel()
        counts = np.bincount(idx, minlength=(4 ** k) * 4).reshape(4 ** k, 4) + self.pseudocount
        self.cond = counts / counts.sum(axis=1, keepdims=True)
        return self

    def _context(self, X: np.ndarray) -> np.ndarray:
        k = self.order
        N, L = X.shape
        ctx = np.zeros((N, L - k), dtype=np.int64)
        for j in range(k):
            ctx = ctx * 4 + X[:, j:L - k + j].astype(np.int64)
        return ctx

    def logprob_positions(self, X: np.ndarray) -> np.ndarray:
        """(N, L) array of log P(x_t | previous ``order`` bases)."""
        N, L = X.shape
        out = np.empty((N, L))
        step = 2000  # chunk rows to bound memory of the (rows, L, 4) arrays
        for a in range(0, N, step):
            out[a:a + step] = self._logprob_chunk(X[a:a + step])
        return out

    def _first_probs(self, X: np.ndarray) -> np.ndarray:
        """(n, 4) composition-adapted zero-order probabilities used for the first ``order`` bases."""
        n, L = X.shape
        if self.adaptive:
            comp = np.stack([(X == b).sum(axis=1) for b in range(4)], axis=1)
            ratio = ((comp + self.local_strength * self.p0) / (L + self.local_strength)) / self.p0
        else:
            ratio = np.ones((n, 4))
        p = self.p0[None, :] * ratio
        return p / p.sum(axis=1, keepdims=True), ratio

    def transition_probs(self, X: np.ndarray) -> np.ndarray:
        """(n, L-order, 4): P(x_t = b | previous ``order`` bases) for every position and base,
        with each sequence's own composition folded in when ``adaptive``. Rows sum to 1."""
        _, ratio = self._first_probs(X)
        if self.order == 0:
            p = np.broadcast_to(self.p0, (len(X), 1, 4)) * ratio[:, None, :]
        else:
            p = self.cond[self._context(X)] * ratio[:, None, :]
        return p / p.sum(axis=2, keepdims=True)

    def _logprob_chunk(self, X: np.ndarray) -> np.ndarray:
        n, L = X.shape
        k = self.order
        out = np.empty((n, L))
        p_first, _ = self._first_probs(X)
        for t in range(min(k, L)):
            out[:, t] = np.log(p_first[np.arange(n), X[:, t]])
        if k == 0:
            out[:] = np.log(p_first[np.arange(n)[:, None], X])
            return out
        p = self.transition_probs(X)                                    # (n, L-k, 4)
        nxt = X[:, k:].astype(np.int64)
        out[:, k:] = np.log(np.take_along_axis(p, nxt[:, :, None], axis=2)[:, :, 0])
        return out

    def window_logprob(self, X: np.ndarray, width: int):
        """Background log-probability of every width-``width`` window on both strands.

        Returns an array ``(N, 2, nwin)``; index 0 is the forward window starting at j,
        index 1 is the reverse complement of the same forward-coordinate window.
        """
        N, L = X.shape
        nwin = L - width + 1
        lf = self.logprob_positions(X)
        lr = self.logprob_positions(revcomp(X))
        cf = np.concatenate([np.zeros((N, 1)), np.cumsum(lf, axis=1)], axis=1)
        cr = np.concatenate([np.zeros((N, 1)), np.cumsum(lr, axis=1)], axis=1)
        j = np.arange(nwin)
        fwd = cf[:, j + width] - cf[:, j]
        # window j (forward coords) is window L-width-j in reverse-complement coords
        rev = cr[:, L - j] - cr[:, L - width - j]
        return np.stack([fwd, rev], axis=1)

    def base_probs(self) -> np.ndarray:
        return self.p0.copy()

    def sample(self, n: int, length: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` sequences of ``length`` bases from the fitted chain."""
        k = self.order
        X = np.zeros((n, length), dtype=np.uint8)
        cum0 = np.cumsum(self.p0)
        for t in range(min(k, length)):
            X[:, t] = np.minimum((rng.random((n, 1)) > cum0).sum(axis=1), 3)
        if k == 0:
            return X if length <= 0 else np.minimum((rng.random((n, length, 1)) > cum0).sum(axis=2), 3).astype(np.uint8)
        cumc = np.cumsum(self.cond, axis=1)
        for t in range(k, length):
            ctx = np.zeros(n, dtype=np.int64)
            for j in range(k):
                ctx = ctx * 4 + X[:, t - k + j]
            X[:, t] = np.minimum((rng.random((n, 1)) > cumc[ctx]).sum(axis=1), 3)
        return X
