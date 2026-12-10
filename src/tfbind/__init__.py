"""tfbind: motif discovery and TF-binding models for ChIP-seq peaks.

Compares an unsupervised ZOOPS Gibbs-sampling motif finder (PWM site model),
a position-specific dinucleotide site model, a k-mer logistic regression and a
CNN, on simulated ChIP-seq peaks (with known ground truth) and on real
ENCODE/JASPAR/hg38 data.
"""

__version__ = "0.1.0"
