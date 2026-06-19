# Research programme

The Form--Law Learning programme studies a disciplined version of the intuition
that learning should not begin with labels alone. In many scientific, industrial,
and low-resource settings, labels are scarce, expensive, or biased, while
unlabeled structure is abundant.

The working hypothesis is:

> A learner that first captures stable form or geometry, then calibrates with a
> small amount of label information, can improve label efficiency, robustness,
> and representation structure under identifiable regimes.

## Core regimes

### 1. Unsupervised geometry-first

Labels are ignored during pretraining. The encoder is trained using structural
objectives such as reconstruction, invariance, smoothness, variance preservation,
or intrinsic-dimension control. A small labeled subset is then used for linear or
light supervised calibration.

### 2. Supervised geometry-informed

Labels are allowed during representation learning through a supervised surrogate
such as cross entropy or an information bottleneck objective. This is not a pure
unsupervised claim. It tests whether geometry regularization improves supervised
learning under low-label regimes.

## Evidence targets

A serious validation should report:

- downstream accuracy/F1/AUC,
- confidence intervals across seeds,
- label-scaling curves,
- ablations of each structural term,
- latent geometry diagnostics,
- robustness under corruptions or shifts,
- failure cases and regimes where geometry-first does not help.

## Claim discipline

Avoid saying that the method redefines machine learning based on limited runs.
The defensible claim is that this repository provides a reproducible framework
for testing geometry-first learning as a label-efficient representation-learning
principle.
