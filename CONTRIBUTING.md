# Contributing

Contributions should preserve the scientific discipline of the repository:

1. Separate unsupervised geometry-first results from supervised geometry-informed results.
2. Report seeds, label fractions, dataset limits, and device information.
3. Add ablations when adding a new structural term.
4. Use `scripts/result_gate.py` before claiming a run is complete.
5. Keep large generated datasets and run folders out of Git unless they are small verified examples.

Development check:

```bash
pip install -e .
pip install -r requirements-dev.txt
python -m pytest
```
