# Reproducibility guide

## Environment

Use Anaconda Prompt on Windows:

```bat
conda create -n form_law python=3.11 -y
conda activate form_law
pip install -e .
pip install -r requirements.txt
python scriptsorm_law_doctor.py
```

## Smoke test

```bat
python scriptsun_tabular_smoke.py --out runs	abular_smoke
python scriptsesult_gate.py --run-dir runs	abular_smoke
```

## Tests

```bat
python -m pytest
```

## Release manifest

```bat
python scriptselease_manifest.py --out RELEASE_MANIFEST_SHA256.txt
```

Commit the manifest with the release tag so that future readers can verify the
exact source files used.
