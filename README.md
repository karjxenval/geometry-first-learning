# Form--Law Learning

**Reusable research software for geometry-first learning under low-label regimes.**

This repository collects and hardens the scripts for the Form--Law / Learning-Law
research programme. The core question is simple:

> Can a model first learn useful geometric or structural form from mostly
> unlabeled data, and then use a small labeled set for calibration more
> efficiently than a purely data-first supervised baseline?

The repository is designed as research software, not as a claim that one method
beats all modern representation-learning systems. It gives a reproducible
framework for testing geometry-first learning, ablations, robustness, and latent
structure diagnostics.

## Repository status

This is a `v0.1.0` research-software release. It contains:

- a full five-dataset validation driver,
- tabular and vision low-label experiments,
- V-GIB-style supervised geometry-informed experiments,
- robustness and geometry diagnostics,
- reusable package utilities under `src/form_law/`,
- smoke tests, result gates, documentation, and legacy provenance scripts.

## Scientific positioning

This repo should be read as evidence for a research programme:

```text
Form / geometry first -> law / structural constraint -> low-label calibration -> robust generalization tests
```

It separates two regimes:

1. **Unsupervised geometry-first learning**: labels are ignored during structural pretraining and used only in calibration.
2. **Supervised geometry-informed V-GIB learning**: labels may enter through an information or classification surrogate during representation training.

Keeping these regimes separate is important. Do not overclaim an unsupervised
result when a script uses a supervised MI/CE surrogate.

## Main scripts

| Script | Purpose |
|---|---|
| `scripts/run_complete_validation.py` | Main five-dataset validation: CIFAR-10, FashionMNIST, PCAM, Breast Cancer, Covertype. |
| `scripts/run_tabular_smoke.py` | Fast lightweight smoke test on Breast Cancer. Good first run. |
| `scripts/run_concept_validation.py` | Earlier concept validation: synthetic manifold and CIFAR-10 low-data. |
| `scripts/run_robustness_validation.py` | CIFAR-10 robustness and geometry metrics. |
| `scripts/run_vgib_cifar_validation.py` | V-GIB-style geometry-informed CIFAR-10 experiment. |
| `scripts/make_concept_figures.py` | Clean concept figures without hard-coded Windows paths. |
| `scripts/plot_results.py` | Generic plotting from result CSVs. |
| `scripts/form_law_doctor.py` | Environment sanity check. |
| `scripts/result_gate.py` | Checks result folders before claiming completion. |
| `scripts/release_manifest.py` | Creates SHA256 release manifest. |

Original uploaded scripts are preserved under `legacy/original_scripts/`.

## Installation

### Anaconda Prompt

```bat
conda create -n form_law python=3.11 -y
conda activate form_law
cd path	oorm-law-learning
pip install -e .
pip install -r requirements.txt
```

For development:

```bat
pip install -r requirements-dev.txt
python -m pytest
```

## First smoke run

```bat
python scriptsorm_law_doctor.py
python scriptsun_tabular_smoke.py --out runs	abular_smoke --label-frac 0.10 --seed 13
python scriptsesult_gate.py --run-dir runs	abular_smoke --min-rows 1
```

Expected outputs:

```text
runs/tabular_smoke/metrics_tabular_smoke.csv
runs/tabular_smoke/run_config.json
runs/tabular_smoke/summary.md
```

## Main five-dataset run

Example CPU/laptop smoke version:

```bat
python scriptsun_complete_validation.py ^
  --data-root .\data ^
  --out-root .unsorm_law_validation_smoke ^
  --datasets fashionmnist breast_cancer ^
  --label-fracs 0.05 ^
  --seeds 13 ^
  --pretrain-epochs 2 ^
  --calib-epochs 2 ^
  --df-epochs 2 ^
  --max-train-samples 2000 ^
  --max-test-samples 1000 ^
  --download 0 ^
  --device cpu
```

Fuller validation:

```bat
python scriptsun_complete_validation.py ^
  --data-root .\data ^
  --out-root .unsorm_law_validation_5datasets ^
  --datasets cifar10 fashionmnist pcam breast_cancer covertype ^
  --label-fracs 0.01 0.05 0.10 ^
  --seeds 13 29 47 ^
  --download 0
```

## Outputs

The complete validation writes:

```text
summary_all_datasets.csv
<dataset>/metrics_per_run.csv
<dataset>/geometry_per_run.csv
<dataset>/summary_by_method_fraction.csv
<dataset>/config.json
<dataset>/seed_<seed>/curves_*.csv
<dataset>/seed_<seed>/latent_pca_*.png
<dataset>/seed_<seed>/confusion_*.png
<dataset>/seed_<seed>/predictions_*.csv
```

## What would make this field-level evidence?

This repo becomes strong evidence only after systematic runs with:

- ERM, geometry-first, no-smoothness, no-dimension, and no-variance ablations,
- repeated seeds and confidence intervals,
- modern baselines where appropriate: SimCLR/BYOL/Barlow Twins/VICReg, supervised contrastive, VIB, and pretrained fine-tuning,
- robustness tests,
- latent geometry diagnostics,
- result gates and reproducibility manifests.

## Citation

See `CITATION.cff`. If using the software before the manuscript is public, cite
the repository release and include the commit hash.

## License

MIT License. See `LICENSE`.
