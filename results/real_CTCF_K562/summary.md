# CTCF_K562: real ChIP-seq run

* peaks: peaks.bed.gz (top 6000 by signalValue, 200 bp around summit)
* genome: hg38.fa
* train / test: 5557 / 443 positives (test chromosomes: chr8, chr9)
* negatives: non-peak flanks 1.5-3 kb from the summit, GC-matched; seed 0
* estimated fraction of peaks carrying the learned motif (gamma): **0.97**
* learned consensus (PWM): `nGGCGCCCCCTGGTGGCCn`

## Held-out performance (test chromosomes)

| model             |   auroc |   auprc |
|:------------------|--------:|--------:|
| GC only           |  0.4979 |  0.492  |
| 6-mer LR          |  0.8762 |  0.8785 |
| PWM (Gibbs)       |  0.9761 |  0.9775 |
| Dinucleotide (EM) |  0.9862 |  0.9877 |
| CNN               |  0.9892 |  0.9907 |

## Paired bootstrap on the test set (500 resamples, AUROC difference)

| comparison | mean diff | 95% CI | CI excludes 0 |
|---|---|---|---|
| PWM (Gibbs) − 6-mer LR | +0.1001 | [+0.0761, +0.1228] | yes |
| Dinucleotide (EM) − PWM (Gibbs) | +0.0101 | [+0.0036, +0.0171] | yes |
| CNN − PWM (Gibbs) | +0.0132 | [+0.0060, +0.0199] | yes |
| CNN − 6-mer LR | +0.1134 | [+0.0907, +0.1352] | yes |


### Similarity to JASPAR (1 = identical; random-PWM baseline ≈ 0.571)

| learned motif | similarity |
|---|---|
| PWM (Gibbs) | 0.949 |
| Dinucleotide (column marginals) | 0.947 |
| CNN filter 15 | 0.904 |
