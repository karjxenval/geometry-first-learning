# Limitations and honest interpretation

This repository is a serious validation base, but it should not be oversold.

Current limitations:

- Some large scripts are research drivers rather than fully modular APIs.
- Vision runs can be compute-heavy.
- V-GIB-style scripts may use labels in representation learning, so they should
  not be described as purely unsupervised geometry-first results.
- Stronger self-supervised baselines should be added for field-level claims.
- Result quality depends on proper repeated-seed execution and data availability.

The correct claim is not that Form--Law Learning has already redefined the field.
The correct claim is that it gives a concrete, reproducible programme for testing
whether structural form learned before label calibration improves low-label
learning and robustness.
