# Methods

This document explains what each component does and why it is built that way. Every claim
here is backed by a test in `tests/` or a measurement in `results/`.

## 1. Problem

A ChIP-seq experiment gives thousands of ~200 bp *peaks* where a transcription factor (TF)
or its complex was pulled down. Two facts make "find the motif" non-trivial:

* **The motif is often present in only a minority of peaks.** The factor may be bound
  indirectly through a co-factor, or the peak may be a different binding mode. A method that
  assumes one site per sequence (OOPS) is forced to invent a site in every peak and dilutes
  the motif.
* **Peaks differ from background in more than the motif** (GC content, CpG content,
  accessibility). A classifier can win by detecting composition rather than binding.

## 2. Data model (ZOOPS)

Each sequence contains **zero or one** site, on either strand, at an unknown position. With
probability `gamma` a sequence has a site (`gamma` is estimated, not given).

* Site of width `w`: drawn from a *site model* (PWM or dinucleotide chain), see §4.
* Everything else: an order-2 Markov background (§3).

For sequence `i` with windows `j` (both strands), the likelihood ratio against pure
background is `r_ij = P_site(window_ij) / P_bg(window_ij)`, and

    P(seq_i) / P_bg(seq_i)  =  (1 - gamma) + gamma * mean_j r_ij.

`mean_j` runs over all valid windows on both strands (a uniform prior over position and
strand). The log of this is the per-sequence score used for classification and for choosing
among restarts.

## 3. Background model (`background.py`)

* Order-k Markov chain (default k=2) fitted on the negative set.
* **Strand-symmetric fit** (`symmetric=True`: counts from the sequences *and* their reverse
  complements). Every window is scored on both strands, so the background must assign
  consistent probabilities to a window and its reverse complement.
* **Composition-adaptive** (`adaptive=True`): each sequence's transition probabilities are
  rescaled by its own base composition relative to the global composition. This soaks up
  sequence-to-sequence GC variation, which would otherwise be exploited by weak,
  low-information "motifs". It is a plug-in (empirical-Bayes) estimate: conditional
  probabilities are normalised, but the model is not a normalised distribution over whole
  sequences. That is fine for likelihood *ratios between windows of the same sequence*.

### Two bugs this design came from (kept as regression tests)

1. With a forward-strand-only background fit, pure-noise data produced a "motif" with
   `gamma ≈ 1` and a log-likelihood ratio around 1,400 — as large as a real motif present in
   10% of peaks. The reverse-strand windows were being scored against a model that was wrong
   for them. Fix: strand-symmetric fit (`test_background_must_be_strand_symmetric_regression`).
2. After that fix, GC heterogeneity still inflated null-data gains (≈52 → ≈16 nats with the
   adaptive background; ≈15–30 is what ~54 free parameters give by chance).

## 4. Site models (`sitemodels.py`)

* **PWM**: independent columns, `theta[k, b]`, estimated as
  `(counts + alpha * bg) / (n + alpha)` (Dirichlet prior centred on the background).
* **Dinucleotide**: position-specific first-order Markov chain,
  `P(x_0) * prod_k P(x_k | x_{k-1})`, with the conditional estimated as
  `(c[k, prev, cur] + beta * theta[k, cur]) / (n_prev + beta)`. The prior `theta[k, ·]` is the
  PWM column, so with little data it *shrinks to the PWM* and only departs from it when the
  data show a real dependency between adjacent positions. This is the idea behind
  dinucleotide-correlation TF-binding models (Siddharthan, PLoS ONE 2010).
  A test verifies that with `beta -> infinity` it equals the PWM and that probabilities over
  all `4^w` windows sum to 1.

## 5. Motif discovery (`gibbs.py`)

1. **Seeding.** Count, for every canonical 6-mer, the number of sequences containing it
   (either strand) in the peaks and in the negatives; rank by a binomial z-score; take the top
   few mutually unrelated 6-mers. Initial site assignments are windows centred on the
   occurrences of each seed. (Random initialisation alone collapses to a degenerate,
   low-information solution when the motif is in few peaks.)
2. **Collapsed Gibbs sampling** (Lawrence et al., Science 1993). For sequence `i`: remove its
   site from the counts; form the predictive PWM from the other sequences; sample
   `{no site} ∪ {every valid (strand, position)}` in proportion to `(1-gamma)` and
   `gamma / n_valid * r_ij`.
3. **Phase shifts.** Every few sweeps, slide the whole alignment by `d ∈ [-6, 6]` columns
   (reverse-strand sites move the opposite way in forward coordinates) with probability
   proportional to `exp(objective)`. Without this the sampler gets stuck one or two columns
   off, because moving a single site never improves the likelihood.
4. **EM polish.** The Gibbs state is refined by EM (vectorised over all windows) to a stable
   PWM, `gamma` and per-sequence site posteriors.
5. **Restart selection.** Seeded and random restarts are compared by the ZOOPS
   log-likelihood ratio; the best is returned.
6. **Further motifs.** `discover_motifs` masks the called sites of each motif (windows
   overlapping them become invalid) and searches again.

## 6. Other models

* **6-mer logistic regression**: canonical 6-mer frequencies (both strands pooled), standardised,
  L2-regularised, C chosen by 3-fold CV. A strong, simple baseline that any motif model should beat.
* **CNN** (PyTorch): Conv1d(4→32, kernel 19) → ReLU → [global max, global mean] → dropout →
  linear. Random reverse-complement augmentation in training; the score averages the logits
  for a sequence and its reverse complement, so it is strand-invariant by construction
  (tested). Early stopping on a 15% validation split. Deliberately small and untuned: it is a
  comparison point, not a state-of-the-art claim. `filter_pwms` turns the most influential
  filters into PWMs from their top-activating windows.
* **GC-only** logistic regression: a negative control (see §7).

## 7. Evaluation design

* **GC-matched negatives**: negatives are drawn from a pool stratified by GC so that
  positives and negatives have the same GC distribution. The benchmark also reports a GC-only
  classifier trained with *random* negatives: in simulation it reaches the same AUROC as the
  best motif model, i.e. without matching you largely measure composition.
* **Train/test split** is by random peak in simulation and **by chromosome** on real data.
* **Ceiling**: if only a fraction `f` of peaks carry the motif, even a perfect detector cannot
  exceed AUROC `f + (1-f)/2`. Reported next to every result so a drop with `f` is not mistaken
  for a failing model. An "oracle" that knows which peaks carry the motif attains it exactly
  (tested).
* **Metrics that don't saturate at the ceiling**: `auroc_motif_peaks` (only peaks that truly
  contain the motif) and `within_auroc` (motif-bearing vs motif-free peaks).
* **Motif recovery** (simulation only): best-alignment PWM similarity (over offset and strand)
  against a random-PWM baseline; site recall/precision (centre within 3 bp); error in `gamma`.
* **Real data**: paired bootstrap of AUROC differences on the same test examples, so
  "A beats B" comes with a confidence interval (`evaluate.paired_bootstrap_ci`).

## 8. Known limitations

* Planted motifs are synthetic. Simulation shows whether a method *can* recover a known
  signal under controlled conditions; it does not show how it behaves on real TFs. Real-data
  results must come from `scripts/run_real.py`.
* The motif width is an input. (A scan over widths with a model-selection criterion would be
  the natural extension.)
* ZOOPS allows at most one site per sequence; real peaks can carry several.
* No evolutionary conservation (as in phylogenetic motif finders) and no chromatin context.
* The background uses sequence-local composition only; repeats are not masked.
* The CNN is small, untuned, and trained on a few thousand sequences; a larger CNN with more
  data may do better.
* Dinucleotide `beta` and the PWM pseudo-count `alpha` are fixed defaults, not tuned.
