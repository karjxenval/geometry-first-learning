# Experiment matrix

| Experiment | Script | Main question | Status |
|---|---|---|---|
| Tabular smoke | `scripts/run_tabular_smoke.py` | Does the repo run end-to-end quickly? | CI/laptop check |
| Concept validation | `scripts/run_concept_validation.py` | Does geometry-first help on synthetic and CIFAR low-data demos? | Legacy research driver |
| Five-dataset validation | `scripts/run_complete_validation.py` | Does geometry-first hold across image and tabular datasets? | Main benchmark driver |
| Robustness validation | `scripts/run_robustness_validation.py` | Does geometry-first improve corruption robustness and geometry metrics? | Extended validation |
| V-GIB CIFAR | `scripts/run_vgib_cifar_validation.py` | Does a supervised geometry-informed objective improve low-label CIFAR? | Related branch |

## Recommended evidence order

1. Run `run_tabular_smoke.py` and `pytest`.
2. Run a two-dataset smoke version of `run_complete_validation.py`.
3. Run full five-dataset validation with repeated seeds.
4. Run robustness validation.
5. Generate a release manifest.
6. Publish a tagged release.
