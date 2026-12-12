"""Position weight matrix helpers: information content, comparison, logos, JASPAR parsing."""

from __future__ import annotations

import numpy as np

LOG2 = np.log(2.0)


def normalize(pwm: np.ndarray) -> np.ndarray:
    pwm = np.asarray(pwm, dtype=float)
    return pwm / pwm.sum(axis=1, keepdims=True)


def revcomp_pwm(pwm: np.ndarray) -> np.ndarray:
    """Reverse complement of a (w, 4) PWM (A<->T and C<->G swap by reversing both axes)."""
    return np.asarray(pwm)[::-1, ::-1]


def information_content(pwm: np.ndarray, bg: np.ndarray | None = None) -> np.ndarray:
    """Per-column information content in bits (relative to ``bg``; uniform by default)."""
    pwm = normalize(pwm)
    bg = np.full(4, 0.25) if bg is None else np.asarray(bg)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pwm > 0, pwm * np.log(pwm / bg), 0.0)
    return terms.sum(axis=1) / LOG2


def consensus(pwm: np.ndarray, min_p: float = 0.5) -> str:
    """Strict consensus: uppercase base if its probability >= ``min_p``, else lowercase 'n'."""
    out = []
    for row in normalize(pwm):
        b = int(np.argmax(row))
        out.append("ACGT"[b] if row[b] >= min_p else "n")
    return "".join(out)


def trim(pwm: np.ndarray, min_ic: float = 0.25) -> np.ndarray:
    """Trim low-information flanks."""
    ic = information_content(pwm)
    keep = np.flatnonzero(ic >= min_ic)
    if len(keep) == 0:
        return pwm
    return pwm[keep[0]: keep[-1] + 1]


def _col_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 - normalised Euclidean distance between probability vectors (1 = identical)."""
    return 1.0 - np.linalg.norm(a - b, axis=-1) / np.sqrt(2.0)


def pwm_similarity(a: np.ndarray, b: np.ndarray, min_overlap_frac: float = 0.8):
    """Best ungapped alignment similarity of two PWMs over both orientations.

    Similarity is the mean per-column ``1 - d/sqrt(2)`` over the overlap, requiring the
    overlap to cover at least ``min_overlap_frac`` of the shorter motif. Returns
    ``(similarity, offset, strand)`` where ``offset`` shifts ``b`` relative to ``a`` and
    ``strand`` is +1 if ``b`` was used as given, -1 if reverse-complemented.

    Note: with random columns the expected similarity is not zero (~0.45 for uniform vs
    random probability vectors), so compare against a null, as ``similarity_null`` does.
    """
    a, b = normalize(a), normalize(b)
    best = (-1.0, 0, 1)
    for strand, bb in ((1, b), (-1, revcomp_pwm(b))):
        wa, wb = len(a), len(bb)
        min_ov = int(np.ceil(min_overlap_frac * min(wa, wb)))
        for off in range(-(wb - min_ov), wa - min_ov + 1):
            lo, hi = max(0, off), min(wa, off + wb)
            if hi - lo < min_ov:
                continue
            s = _col_similarity(a[lo:hi], bb[lo - off: hi - off]).mean()
            if s > best[0]:
                best = (float(s), off, strand)
    return best


def orient_and_align(ref: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Re-express ``p`` in the orientation and column frame of ``ref`` (for side-by-side logos).

    Motif finders cannot know which strand a motif is "written" on, so a learned PWM is often
    the reverse complement of the reference and offset from it. This applies the best
    alignment found by ``pwm_similarity`` and returns a PWM with ``len(ref)`` columns
    (uniform where ``p`` does not reach).
    """
    ref, p = normalize(ref), normalize(p)
    _, off, strand = pwm_similarity(ref, p)
    q = p if strand == 1 else revcomp_pwm(p)
    out = np.full_like(ref, 0.25)
    for k in range(len(q)):
        j = k + off
        if 0 <= j < len(ref):
            out[j] = q[k]
    return out


def similarity_null(a: np.ndarray, n: int = 200, seed: int = 0) -> float:
    """Mean best-alignment similarity of ``a`` to random Dirichlet PWMs of the same width."""
    rng = np.random.default_rng(seed)
    vals = [pwm_similarity(a, rng.dirichlet(np.ones(4) * 0.5, size=len(a)))[0] for _ in range(n)]
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# JASPAR
# --------------------------------------------------------------------------- #
def read_jaspar(path) -> tuple[str, np.ndarray]:
    """Parse a single-matrix JASPAR-format file (``.jaspar`` / ``.pfm``) into a (w, 4) PWM."""
    name, rows = "", {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = " ".join(line[1:].split())   # tabs would show as a box in plot titles
                continue
            letter = line[0].upper()
            nums = line.replace("[", " ").replace("]", " ")[1:].split()
            rows[letter] = np.array([float(x) for x in nums])
    if not all(k in rows for k in "ACGT"):
        raise ValueError(f"{path}: expected A, C, G, T rows")
    counts = np.stack([rows[k] for k in "ACGT"], axis=1)
    return name, normalize(counts + 1e-3)


# --------------------------------------------------------------------------- #
# Logo (no external dependency)
# --------------------------------------------------------------------------- #
_COLORS = {"A": "#2ca02c", "C": "#1f77b4", "G": "#ff9f1c", "T": "#d62728"}


def plot_logo(pwm: np.ndarray, ax=None, title: str | None = None, bg: np.ndarray | None = None):
    """Sequence logo (letter heights = p * information content, in bits)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    pwm = normalize(pwm)
    ic = information_content(pwm, bg)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(3, 0.35 * len(pwm)), 1.8))
    for pos, (row, h) in enumerate(zip(pwm, ic)):
        y = 0.0
        for b in np.argsort(row):  # smallest at the bottom
            height = row[b] * h
            if height < 1e-3:
                continue
            letter = "ACGT"[b]
            tp = TextPath((0, 0), letter, size=1, prop={"family": "DejaVu Sans", "weight": "bold"})
            bb = tp.get_extents()
            tr = (Affine2D().translate(-bb.x0, -bb.y0)
                  .scale(0.9 / bb.width, height / bb.height).translate(pos + 0.05, y))
            ax.add_patch(PathPatch(tr.transform_path(tp), fc=_COLORS[letter], ec="none"))
            y += height
    ax.set_xlim(0, len(pwm))
    ax.set_ylim(0, 2.05)
    ax.set_xticks(np.arange(len(pwm)) + 0.5)
    ax.set_xticklabels(np.arange(1, len(pwm) + 1), fontsize=7)
    ax.set_ylabel("bits")
    if title:
        ax.set_title(title, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax
