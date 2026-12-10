"""Sequence utilities: integer encoding, reverse complement, I/O, GC-matched negatives.

Sequences are stored as ``uint8`` arrays with A=0, C=1, G=2, T=3 and N=4.
Peaks are fixed-width windows (e.g. 200 bp centred on the peak summit) so a set
of sequences is a dense ``(N, L)`` array.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

ALPHABET = "ACGT"
_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(ALPHABET):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def encode(seq: str) -> np.ndarray:
    """Encode a DNA string as a uint8 array (A,C,G,T -> 0..3, anything else -> 4)."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def decode(arr) -> str:
    return "".join("ACGTN"[min(int(x), 4)] for x in np.asarray(arr))


def encode_many(seqs: list[str]) -> np.ndarray:
    """Encode equal-length strings into an (N, L) uint8 array."""
    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(f"all sequences must have equal length, got {sorted(lengths)[:5]}")
    return np.stack([encode(s) for s in seqs])


def revcomp(arr: np.ndarray) -> np.ndarray:
    """Reverse complement along the last axis. N (4) stays N."""
    a = np.asarray(arr)
    out = np.where(a < 4, 3 - a.astype(np.int16), 4).astype(np.uint8)
    return out[..., ::-1]


def drop_ambiguous(X: np.ndarray, *others):
    """Remove sequences containing N. Returns (X, *others) filtered consistently."""
    keep = (X < 4).all(axis=1)
    return (X[keep],) + tuple(o[keep] for o in others)


def one_hot(X: np.ndarray) -> np.ndarray:
    """(N, L) ints -> (N, 4, L) float32 one-hot (channels first, for conv layers)."""
    N, L = X.shape
    out = np.zeros((N, 4, L), dtype=np.float32)
    for b in range(4):
        out[:, b, :] = X == b
    return out


def gc_content(X: np.ndarray) -> np.ndarray:
    return ((X == 1) | (X == 2)).mean(axis=1)


def base_freqs(X: np.ndarray) -> np.ndarray:
    counts = np.bincount(X.ravel(), minlength=5)[:4].astype(float)
    return counts / counts.sum()


# --------------------------------------------------------------------------- #
# FASTA / BED / narrowPeak
# --------------------------------------------------------------------------- #
def _open(path):
    path = str(path)
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def read_fasta(path) -> dict[str, str]:
    """Read a (small) FASTA into a dict. For genomes use pyfaidx instead."""
    seqs: dict[str, list[str]] = {}
    name = None
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif name is not None:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


NARROWPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand",
                   "signal", "pvalue", "qvalue", "summit"]


def read_narrowpeak(path):
    """Read an ENCODE narrowPeak / BED file into a DataFrame (extra columns optional)."""
    import pandas as pd

    df = pd.read_csv(path, sep="\t", header=None, comment="#")
    df.columns = NARROWPEAK_COLS[: df.shape[1]]
    if "summit" not in df:
        df["summit"] = (df["end"] - df["start"]) // 2
    return df


def peak_windows(df, width: int = 200):
    """Fixed-width windows centred on each peak summit: returns (chrom, start, end) arrays."""
    centre = df["start"].to_numpy() + df["summit"].to_numpy()
    start = centre - width // 2
    return df["chrom"].to_numpy(), start, start + width


def fetch_windows(genome_fasta, chroms, starts, ends) -> tuple[np.ndarray, np.ndarray]:
    """Fetch windows from an indexed genome (needs pyfaidx). Returns (X, kept_mask).

    Windows running off a chromosome end, or containing N, are dropped (kept_mask False).
    """
    from pyfaidx import Fasta

    fa = Fasta(str(genome_fasta), as_raw=True, sequence_always_upper=True)
    seqs, keep = [], np.zeros(len(chroms), dtype=bool)
    width = int(ends[0] - starts[0])
    for i, (c, s, e) in enumerate(zip(chroms, starts, ends)):
        if c not in fa or s < 0 or e > len(fa[c]):
            continue
        enc = encode(str(fa[c][int(s):int(e)]))
        if enc.shape[0] == width and (enc < 4).all():
            seqs.append(enc)
            keep[i] = True
    return np.stack(seqs), keep


# --------------------------------------------------------------------------- #
# Negatives
# --------------------------------------------------------------------------- #
def gc_matched_sample(pos: np.ndarray, pool: np.ndarray, rng: np.random.Generator,
                      ratio: float = 1.0, n_bins: int = 20) -> np.ndarray:
    """Indices into ``pool`` whose GC distribution matches ``pos`` (stratified by GC bins).

    For each GC bin we draw ``ratio * (#positives in the bin)`` pool sequences. If a bin has
    too few pool sequences we sample with replacement from it and emit a warning.
    """
    import warnings

    gp, gq = gc_content(pos), gc_content(pool)
    edges = np.quantile(gp, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -1.0, 2.0
    bp, bq = np.digitize(gp, edges[1:-1]), np.digitize(gq, edges[1:-1])
    chosen = []
    for b in range(n_bins):
        need = int(round(ratio * (bp == b).sum()))
        cand = np.flatnonzero(bq == b)
        if need == 0:
            continue
        if len(cand) == 0:
            warnings.warn(f"GC bin {b} has no pool sequences; skipped")
            continue
        replace = len(cand) < need
        if replace:
            warnings.warn(f"GC bin {b}: pool too small ({len(cand)} < {need}); sampling with replacement")
        chosen.append(rng.choice(cand, size=need, replace=replace))
    return np.concatenate(chosen)


def split_by_group(groups: np.ndarray, test_groups) -> np.ndarray:
    """Boolean mask: True where ``groups`` (e.g. chromosome names) is in ``test_groups``."""
    return np.isin(groups, list(test_groups))


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
