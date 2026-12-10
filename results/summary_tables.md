# Simulation benchmark summary (mean ± s.d. over seeds)

Held-out AUROC with GC-matched negatives. `ceiling` = best any motif detector can do.


## Independent-column motif: AUROC

| model | 100% | 50% | 25% | 10% | 5% |
|---|---|---|---|---|---|
| GC only (unmatched negs) | 0.763 ± 0.003 | 0.729 ± 0.005 | 0.714 ± 0.004 | 0.703 ± 0.005 | 0.699 ± 0.005 |
| GC only (matched negs) | 0.501 ± 0.001 | 0.501 ± 0.001 | 0.501 ± 0.001 | 0.500 ± 0.000 | 0.501 ± 0.001 |
| 6-mer LR | 0.763 ± 0.014 | 0.578 ± 0.008 | 0.533 ± 0.005 | 0.496 ± 0.006 | 0.506 ± 0.024 |
| PWM (Gibbs) | 0.971 ± 0.005 | 0.735 ± 0.011 | 0.616 ± 0.008 | 0.544 ± 0.007 | 0.522 ± 0.015 |
| Dinucleotide (EM) | 0.969 ± 0.006 | 0.730 ± 0.009 | 0.613 ± 0.009 | 0.543 ± 0.009 | 0.520 ± 0.014 |
| CNN | 0.956 ± 0.007 | 0.730 ± 0.004 | 0.609 ± 0.009 | 0.516 ± 0.026 | 0.495 ± 0.012 |
| Oracle | 1.000 ± 0.000 | 0.748 ± 0.007 | 0.629 ± 0.006 | 0.549 ± 0.004 | 0.525 ± 0.002 |
| *ceiling* | 1.000 | 0.748 | 0.629 | 0.549 | 0.525 |

## Dependent-column motif: AUROC

| model | 100% | 50% | 25% | 10% | 5% |
|---|---|---|---|---|---|
| GC only (unmatched negs) | 0.767 ± 0.003 | 0.731 ± 0.005 | 0.715 ± 0.006 | 0.703 ± 0.005 | 0.699 ± 0.004 |
| GC only (matched negs) | 0.501 ± 0.001 | 0.501 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.001 | 0.501 ± 0.001 |
| 6-mer LR | 0.781 ± 0.008 | 0.578 ± 0.012 | 0.547 ± 0.008 | 0.508 ± 0.010 | 0.504 ± 0.011 |
| PWM (Gibbs) | 0.970 ± 0.002 | 0.731 ± 0.006 | 0.618 ± 0.016 | 0.545 ± 0.013 | 0.530 ± 0.012 |
| Dinucleotide (EM) | 0.972 ± 0.002 | 0.729 ± 0.005 | 0.617 ± 0.016 | 0.541 ± 0.010 | 0.527 ± 0.016 |
| CNN | 0.955 ± 0.004 | 0.727 ± 0.006 | 0.615 ± 0.006 | 0.510 ± 0.033 | 0.501 ± 0.010 |
| Oracle | 1.000 ± 0.000 | 0.748 ± 0.007 | 0.629 ± 0.006 | 0.549 ± 0.004 | 0.525 ± 0.002 |
| *ceiling* | 1.000 | 0.748 | 0.629 | 0.549 | 0.525 |

## Motif recovery by the Gibbs sampler (mean over seeds, both motif types)

| true fraction | PWM similarity | random baseline | site recall | site precision | γ estimate |
|---|---|---|---|---|---|
| 100% | 0.987 | 0.589 | 0.95 | 0.96 | 0.985 |
| 50% | 0.982 | 0.589 | 0.87 | 0.92 | 0.485 |
| 25% | 0.974 | 0.589 | 0.82 | 0.91 | 0.246 |
| 10% | 0.956 | 0.589 | 0.75 | 0.87 | 0.096 |
| 5% | 0.867 | 0.589 | 0.60 | 0.63 | 0.056 |

Best CNN filter similarity to planted PWM: 0.815 (mean over runs).


## Weak motif: dinucleotide vs PWM site model (paired by seed)

| motif | frac | metric | PWM | Dinucleotide | Δ (Din − PWM) | seeds improved |
|---|---|---|---|---|---|---|
| independent | 100% | auroc | 0.757 | 0.746 | -0.0107 ± 0.0018 | 0/5 |
| independent | 50% | auroc | 0.625 | 0.616 | -0.0090 ± 0.0068 | 1/5 |
| independent | 50% | within_auroc | 0.747 | 0.726 | -0.0208 ± 0.0072 | 0/5 |
| dependent | 100% | auroc | 0.781 | 0.789 | +0.0085 ± 0.0049 | 5/5 |
| dependent | 50% | auroc | 0.639 | 0.646 | +0.0070 ± 0.0066 | 4/5 |
| dependent | 50% | within_auroc | 0.780 | 0.780 | +0.0008 ± 0.0059 | 3/5 |
