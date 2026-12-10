"""Peak-vs-background classifiers built on the same footing.

All models expose ``fit(X_pos, X_neg)`` and ``score(X) -> (N,) higher = more peak-like``.

* ``GCOnly``    - control: logistic regression on GC content (should be ~0.5 with matched negatives).
* ``KmerLR``    - logistic regression on canonical 6-mer frequencies (strong, simple baseline).
* ``PWMModel``  - unsupervised ZOOPS Gibbs motif + PWM site model; score = log mean likelihood ratio.
* ``DinucModel``- same, but the site model is a position-specific dinucleotide Markov chain,
                  fitted by EM from the PWM solution.
* ``CNNModel``  - one-layer convolutional network (PyTorch) with reverse-complement augmentation.
"""

from __future__ import annotations

import numpy as np

from .background import MarkovBackground
from .gibbs import MotifFit, _kmer_matrix, _revcomp_kmer_index, fit_motif
from .seqio import gc_content, one_hot, revcomp
from .sitemodels import DinucSite, WindowSet, em_fit, em_step, sequence_scores


class GCOnly:
    name = "GC only"

    def fit(self, X_pos, X_neg):
        from sklearn.linear_model import LogisticRegression

        X = np.concatenate([X_pos, X_neg])
        y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_neg))]
        self.clf = LogisticRegression().fit(gc_content(X)[:, None], y)
        return self

    def score(self, X):
        return self.clf.decision_function(gc_content(X)[:, None])


class KmerLR:
    name = "6-mer LR"

    def __init__(self, k: int = 6):
        self.k = k
        self._canon = np.minimum(np.arange(4 ** k), _revcomp_kmer_index(k))
        self._cols = np.unique(self._canon)

    def _features(self, X):
        idx = self._canon[_kmer_matrix(X, self.k)]
        F = np.zeros((len(X), 4 ** self.k))
        for i in range(len(X)):
            F[i] = np.bincount(idx[i], minlength=4 ** self.k)
        return F[:, self._cols] / idx.shape[1]

    def fit(self, X_pos, X_neg):
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        import warnings

        X = np.concatenate([X_pos, X_neg])
        y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_neg))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)   # scikit-learn API-transition notices
            self.clf = make_pipeline(
                StandardScaler(),
                LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1], cv=3, max_iter=2000,
                                     scoring="roc_auc"),
            ).fit(self._features(X), y)
        return self

    def score(self, X):
        return self.clf.decision_function(self._features(X))


class PWMModel:
    name = "PWM (Gibbs)"

    def __init__(self, width: int = 18, bg_order: int = 2, seed: int = 0, **gibbs_kw):
        self.width, self.bg_order, self.seed, self.gibbs_kw = width, bg_order, seed, gibbs_kw

    def fit(self, X_pos, X_neg):
        self.bg = MarkovBackground(self.bg_order).fit(X_neg)
        self.fit_ = fit_motif(X_pos, self.width, self.bg, X_ref=X_neg, seed=self.seed,
                              **self.gibbs_kw)
        self.site = self.fit_.site
        return self

    @property
    def pwm(self):
        return self.site.pwm()

    def score(self, X):
        return sequence_scores(WindowSet(X, self.width, self.bg), self.site)


class DinucModel(PWMModel):
    name = "Dinucleotide (EM)"

    def __init__(self, width: int = 18, beta: float = 4.0, em_iter: int = 15, **kw):
        super().__init__(width, **kw)
        self.beta, self.em_iter = beta, em_iter

    def fit(self, X_pos, X_neg, pwm_model: PWMModel | None = None):
        """Reuses an already-fitted ``pwm_model`` as the initialisation when given, so the two
        models differ only in the site model (and the EM refinement), not in the search."""
        if pwm_model is None:
            pwm_model = PWMModel(self.width, self.bg_order, self.seed, **self.gibbs_kw)
            pwm_model.fit(X_pos, X_neg)
        self.bg, self.fit_ = pwm_model.bg, pwm_model.fit_
        ws = WindowSet(X_pos, self.width, self.bg)
        site = DinucSite(self.width, self.bg.base_probs(), beta=self.beta)
        gamma = self.fit_.gamma
        # initialise: posterior weights under the PWM solution, then EM with the richer model
        gamma, _, _, _ = em_step(ws, pwm_model.site, gamma, site)
        self.gamma, _, _, _ = em_fit(ws, site, gamma, n_iter=self.em_iter)
        self.site = site
        return self


class CNNModel:
    name = "CNN"

    def __init__(self, n_filters: int = 32, kernel: int = 19, epochs: int = 40, lr: float = 2e-3,
                 batch: int = 128, dropout: float = 0.3, weight_decay: float = 1e-3,
                 patience: int = 6, seed: int = 0, threads: int = 1):
        self.cfg = dict(n_filters=n_filters, kernel=kernel, epochs=epochs, lr=lr, batch=batch,
                        dropout=dropout, weight_decay=weight_decay, patience=patience)
        self.seed, self.threads = seed, threads

    @staticmethod
    def available() -> bool:
        try:
            import torch  # noqa: F401
            return True
        except Exception:
            return False

    def _build(self):
        import torch
        from torch import nn

        F, K, p = self.cfg["n_filters"], self.cfg["kernel"], self.cfg["dropout"]

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.conv = nn.Conv1d(4, F, K)
                s.drop = nn.Dropout(p)
                s.head = nn.Linear(2 * F, 1)

            def features(s, x):
                a = torch.relu(s.conv(x))
                return a.amax(dim=2), a.mean(dim=2)

            def forward(s, x):
                mx, mn = s.features(x)
                return s.head(s.drop(torch.cat([mx, mn], dim=1))).squeeze(1)

        return Net()

    def fit(self, X_pos, X_neg):
        import torch
        from torch import nn

        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.concatenate([X_pos, X_neg])
        y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_neg))].astype(np.float32)
        perm = rng.permutation(len(X))
        n_val = int(0.15 * len(X))
        va, tr = perm[:n_val], perm[n_val:]
        Xt = torch.from_numpy(one_hot(X))
        yt = torch.from_numpy(y)
        self.net = self._build()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"],
                               weight_decay=self.cfg["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.cfg["epochs"]):
            self.net.train()
            order = torch.from_numpy(rng.permutation(tr))
            for a in range(0, len(order), self.cfg["batch"]):
                b = order[a:a + self.cfg["batch"]]
                xb, yb = Xt[b], yt[b]
                flip = torch.rand(len(b)) < 0.5                    # reverse-complement augmentation
                xb = torch.where(flip[:, None, None], xb.flip(dims=(1, 2)), xb)
                opt.zero_grad()
                loss_fn(self.net(xb), yb).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = loss_fn(self._logits(Xt[va]), yt[va]).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.epochs_run = epoch + 1
        return self

    def _logits(self, xt):
        """Average over both strands: logit(x) and logit(revcomp(x))."""
        return 0.5 * (self.net(xt) + self.net(xt.flip(dims=(1, 2))))

    def score(self, X):
        import torch

        out = []
        with torch.no_grad():
            for a in range(0, len(X), 1024):
                out.append(self._logits(torch.from_numpy(one_hot(X[a:a + 1024]))).numpy())
        return np.concatenate(out)

    # --- interpretation ----------------------------------------------------------
    def filter_pwms(self, X_pos, top: int = 3, n_windows: int = 200):
        """PWMs of the ``top`` most influential first-layer filters, built from the
        ``n_windows`` highest-activating windows in ``X_pos`` (forward strand only).

        Influence = mean absolute contribution of the filter's pooled features to the logit.
        Returns a list of (filter_index, influence, pwm).
        """
        import torch

        K = self.cfg["kernel"]
        xt = torch.from_numpy(one_hot(X_pos))
        with torch.no_grad():
            act = torch.relu(self.net.conv(xt))                       # (N, F, L-K+1)
            mx, mn = act.amax(dim=2), act.mean(dim=2)
            W = self.net.head.weight[0]
            F = self.cfg["n_filters"]
            contrib = (mx * W[:F] + mn * W[F:]).abs().mean(dim=0).numpy()
        out = []
        for f in np.argsort(-contrib)[:top]:
            a = act[:, f, :].numpy()
            flat = np.argsort(-a.ravel())[:n_windows]
            rows, cols = np.unravel_index(flat, a.shape)
            wins = np.stack([X_pos[r, c:c + K] for r, c in zip(rows, cols)])
            counts = np.stack([np.bincount(wins[:, k], minlength=4) for k in range(K)]) + 0.5
            out.append((int(f), float(contrib[f]), counts / counts.sum(axis=1, keepdims=True)))
        return out
