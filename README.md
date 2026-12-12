# tfbind: motif discovery and TF-binding models for ChIP-seq peaks

A from-scratch benchmark of four ways to model where a transcription factor binds, built around
one hard, common situation: **the motif is present in only a minority of the peaks**, and the
peaks differ from background in ways (GC content) that have nothing to do with binding.

| model | what it is |
|---|---|
| **PWM (Gibbs)** | unsupervised ZOOPS Gibbs sampler (zero-or-one site per peak, both strands, estimated fraction γ of peaks with a site), seeded from over-represented k-mers, phase-shift moves, EM polish |
| **Dinucleotide (EM)** | same search, but the site model is a position-specific first-order Markov chain, shrunk toward the PWM, so it can capture dependencies between adjacent positions |
| **6-mer LR** | logistic regression on canonical 6-mer frequencies |
| **CNN** | small 1-layer PyTorch convolutional network with reverse-complement augmentation |

Everything is evaluated against **GC-matched negatives** and, in simulation, against a **known
planted motif**, so "the model recovered the motif" is something that can be measured.

> **Status of the evidence.** The key findings below are on *simulated* ChIP-seq data with
> synthetic motifs: they show what the methods can and cannot do under controlled conditions.
> One real dataset has been run so far, CTCF in K562 (ENCODE, GRCh38); see
> [Real-data results](#real-data-results).

## Key findings (simulation)

Setup: 1,500 training and 1,500 test peaks per run (+ 10× as many background windows, then
GC-matched), 3 seeds × {independent, dependent} motif = 6 runs per fraction. Full tables:
[`results/summary_tables.md`](results/summary_tables.md).

![AUROC vs fraction](results/figures/fig1_auroc_vs_fraction.png)

1. **The PWM model reaches the theoretical ceiling.** If only a fraction *f* of peaks carry the
   motif, no detector can beat AUROC *f* + (1−*f*)/2 (dashed line; an oracle that knows which
   peaks have the motif attains it exactly). The Gibbs PWM is within about 0.03 AUROC of that
   ceiling at every fraction from 100% down to 5% (mean gap −0.030 at 100%, ≤ 0.015 below 50%).
2. **The 6-mer baseline collapses first**: 0.76 AUROC at 100% → chance (0.50) at 10%, while the
   PWM keeps 0.54 against a ceiling of 0.55. A short exact word is a poor model of a degenerate,
   18-bp motif.
3. **The small CNN trails the PWM** and reaches chance at ≤10% (0.51 at 10%, 0.50 at 5%). It
   does learn the motif at high fractions (best filter vs. truth: similarity 0.89–0.90 at ≥25%).
   It is deliberately small and untuned and sees only ~1,500 positives, so this says little
   about CNNs in general.
4. **GC matching matters more than the choice of model.** With random negatives, a classifier
   that sees *only GC content* scores 0.73 AUROC (motif in 50% of peaks), the same as the best
   motif model with matched negatives (0.735); and the motif models' own scores inflate to 0.79
   on unmatched negatives (presumably because the planted motif is GC-rich; I did not test that
   explanation separately).

   ![negatives](results/figures/fig3_negative_selection.png)

5. **Minority motifs are recovered and their prevalence is estimated.**

   ![recovery](results/figures/fig2_motif_recovery.png)

   | true fraction of peaks with motif | runs recovering the motif | lowest PWM similarity among recovered runs | mean abs. error of γ̂ |
   |---|---|---|---|
   | 100% | 6/6 | ≥ 0.98 | 0.015 |
   | 25% | 6/6 | ≥ 0.97 | 0.011 |
   | 10% | 6/6 | ≥ 0.94 | 0.006 |
   | **5%** (≈ 70 true sites in 1,500 peaks) | **5/6** | ≥ 0.91 | 0.006 |

   "Recovered" = similarity to the planted PWM > 0.8 (random-PWM baseline 0.59). At 5% one run
   missed the motif: the top enriched 6-mers did not include it. That is the detection limit of
   this sampler at this sample size, not a rounding error. (During development the default was 4
   seed k-mers; one 5% run failed. Raising it to 8 fixed that run, but a different 5% run now
   fails, so more seeds do not remove the limit. All benchmark numbers come from the final code.)

   ![logos](results/figures/fig5_recovered_logos.png)

6. **Several motifs by sequential masking.** In one illustrative run, after masking the called
   sites of motif A the second search recovers a different, independent motif B (similarity 0.92).

   ![two motifs](results/figures/fig6_two_motifs.png)

7. **A richer site model helps only when there is something to model, and costs a little when
   there is not.** With a *weak* planted motif (so classification is not saturated), the
   dinucleotide model beat the PWM by +0.0085 AUROC (5/5 seeds) at 100% when the motif had a
   planted adjacent-position dependency, and lost by −0.011 (0/5 seeds) when it did not.
   With strong motifs (figure 1) the two are indistinguishable. The effect is small and rests on
   5 seeds; on real data use the paired bootstrap that `run_real.py` reports before claiming a
   difference.

   ![dinuc](results/figures/fig4_dinucleotide_weak_motif.png)

## Real-data results

<!-- REAL-DATA-RESULTS:START -->
### CTCF in K562

Input: ENCODE CTCF ChIP-seq peaks for K562, GRCh38 narrowPeak file
[`ENCFF016NHU`](https://www.encodeproject.org/files/ENCFF016NHU/); the 6,000 strongest peaks
by signalValue, 200 bp around each summit; JASPAR `MA0139.1` as the reference motif; motif
width 19; seed 0. Negatives are non-peak flanks 1.5–3 kb from each summit, GC-matched.
Training on all chromosomes except chr8 and chr9 (5,557 positives / 5,557 negatives);
testing on chr8 and chr9 (443 / 443). Full output:
[`results/real_CTCF_K562/summary.md`](results/real_CTCF_K562/summary.md).

**Held-out performance (chr8, chr9)**

| model | AUROC | AUPRC |
|---|---|---|
| GC only | 0.498 | 0.492 |
| 6-mer LR | 0.876 | 0.879 |
| PWM (Gibbs) | 0.976 | 0.977 |
| Dinucleotide (EM) | 0.986 | 0.988 |
| CNN | 0.989 | 0.991 |

**Paired bootstrap on the test set** (500 resamples, AUROC difference)

| comparison | mean diff | 95% CI |
|---|---|---|
| PWM (Gibbs) − 6-mer LR | +0.100 | [+0.076, +0.123] |
| Dinucleotide (EM) − PWM (Gibbs) | +0.010 | [+0.004, +0.017] |
| CNN − PWM (Gibbs) | +0.013 | [+0.006, +0.020] |
| CNN − 6-mer LR | +0.113 | [+0.091, +0.135] |

**Learned motif vs. JASPAR `MA0139.1`** (similarity, 1 = identical; random-PWM baseline ≈ 0.57)

| learned motif | similarity |
|---|---|
| PWM (Gibbs) | 0.949 |
| Dinucleotide (column marginals) | 0.947 |
| CNN filter 15 | 0.904 |

![CTCF logos](results/real_CTCF_K562/logos.png)

What this run shows:

* **The sampler recovers CTCF without being told what it is.** The unsupervised Gibbs PWM
  (consensus `nGGCGCCCCCTGGTGGCCn`, the reverse-complement orientation of `MA0139.1`) has
  similarity 0.949 to the JASPAR matrix, against a random-PWM baseline of 0.57. It estimates
  that 97% of these strong peaks carry the motif (γ = 0.97).
* **The negatives are well matched.** GC content alone is at chance (0.498 AUROC), so the
  models are not separating peaks from background by composition.
* **A degenerate motif beats short exact words by a wide margin** (PWM − 6-mer LR: +0.100
  AUROC, 95% CI [+0.076, +0.123]), as in the simulation.
* **The dinucleotide model improves on the PWM** (+0.010, CI [+0.004, +0.017]). In the
  simulation it helped only when the planted motif had adjacent-position dependencies, so this
  is consistent with such dependencies in real CTCF sites; this run alone does not prove it.
* **The small CNN is slightly ahead of the PWM** (+0.013, CI [+0.006, +0.020]). The CNN and the
  dinucleotide model were not compared directly.

Caveats: one factor, one cell line, one seed, and 443 test peaks. CTCF is an easy factor (a
long, strong motif in almost every strong peak), so every motif model is near the top of the
scale and the differences between them are about 0.01 AUROC. A factor with a shorter or less
dominant motif (for example GATA1 or TAL1 in K562) is the next test.
<!-- REAL-DATA-RESULTS:END -->

## Reproduce

```bash
pip install -e ".[real,dev]" tabulate          # add:  pip install torch   for the CNN
pytest -q -m "not slow"                        # ~1 min;  pytest -q  includes the slow test
python scripts/run_benchmark.py main --seeds 3 # ~15-30 min on 2 cores -> results/raw_main.csv
python scripts/run_benchmark.py weak --seeds 5 # ~5-10 min             -> results/raw_weak.csv
python scripts/make_figures.py --logos         # figures + results/summary_tables.md
```

### Run on real ChIP-seq data

1. **Peaks.** On the [ENCODE portal](https://www.encodeproject.org/) search *Assay: ChIP-seq*,
   a *Target* (e.g. CTCF), a *Biosample* (e.g. K562), *Genome assembly: GRCh38*. Download a
   **bed narrowPeak** file (an IDR-thresholded / optimal peak set is a good choice), e.g. `peaks.bed.gz`.
   The CTCF run above used `ENCFF016NHU`.
2. **Genome.** `wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz && gunzip hg38.fa.gz`
   (`pyfaidx` builds the index on first use).
3. **Reference motif** (optional but recommended as a sanity check): download the factor's matrix
   from [JASPAR](https://jaspar.elixir.no/) in *JASPAR* format (e.g. `MA0139.1` for CTCF).
4. **Run**
   ```bash
   python scripts/run_real.py --peaks peaks.bed.gz --genome hg38.fa --name CTCF_K562 \
       --jaspar MA0139.1.jaspar --motif-width 19
   # for a factor whose peaks carry several motifs, also search for more:
   #   --extra-widths 10 12
   ```
   Output: `results/real_<name>/{summary.md, metrics.csv, logos.png}`. It uses the strongest 6,000
   peaks, negatives from non-peak flanks 1.5–3 kb away (GC-matched), a split by chromosome (test =
   chr8, chr9), and reports paired-bootstrap confidence intervals for model differences.

Smoke-test the real-data code path without downloading anything (synthetic genome; says nothing
about biology):

```bash
python scripts/make_toy_genome.py --out toy_data
python scripts/run_real.py --peaks toy_data/toy_peaks.narrowPeak --genome toy_data/toy_genome.fa \
    --name toy --jaspar toy_data/toy_motif.jaspar --motif-width 18 --top-peaks 2000
```

## What went wrong on the way (and is now a regression test)

* **A strand-asymmetric background produced a "motif" out of pure noise.** Each window is scored
  on both strands, but the background Markov model was fitted to the forward strand only. On
  data with *no* motif the sampler returned a degenerate low-information PWM with γ≈1 and a
  log-likelihood ratio of ~1,400, as large as a genuine motif in 10% of peaks. Fixing the fit
  to be strand-symmetric reduced it to ~16–30 (about what 54 free parameters give by chance).
  `test_background_must_be_strand_symmetric_regression`.
* **Sequence-to-sequence GC variation** added a further spurious gain (≈52 → ≈16 nats) until the
  background was made composition-adaptive.
* **Random initialisation fails for minority motifs** (every restart collapsed to the
  degenerate solution), hence the k-mer seeding; and a one-column offset trap, hence the
  phase-shift moves.
* **Seed recall** limits detection at ~5% prevalence (see finding 5).

Details and the maths: [`docs/METHODS.md`](docs/METHODS.md).

## Limitations

* The key findings use synthetic motifs and a simulated background. Real data so far is one
  factor (CTCF, K562), one seed, and CTCF is an easy factor for every motif model.
* The motif width is an input (no model-selection over widths).
* At most one site per sequence (ZOOPS); no phylogenetic conservation; repeats not masked.
* The CNN is small and untuned; the PWM/dinucleotide pseudo-counts are fixed defaults.
* 3 seeds (main) and 5 seeds (weak-motif) give indicative, not definitive, variability estimates.

## Layout

```
src/tfbind/   seqio  background  pwm  sitemodels  gibbs  models  evaluate  simulate  benchmark
scripts/      run_benchmark.py  make_figures.py  run_real.py  make_toy_genome.py
tests/        44 tests: brute-force checks of the maths, simulator fidelity, regression tests
docs/         METHODS.md
results/      raw_*.csv, summary_tables.md, figures/, real_<name>/ (real-data runs)
```

## References

* Lawrence et al., *Detecting subtle sequence signals: a Gibbs sampling strategy for multiple
  alignment*, Science 1993 (the sampler and its phase-shift move).
* R. Siddharthan, PLoS ONE 2010 (dinucleotide correlations in transcription-factor binding-site
  models), the motivation for the dinucleotide site model.
* R. Siddharthan et al., *THiCweed*, Nucleic Acids Research 2018 (large ChIP-seq peak sets where
  the motif occurs in only a fraction of peaks).
* ENCODE Project Consortium; JASPAR database.

MIT licence.
