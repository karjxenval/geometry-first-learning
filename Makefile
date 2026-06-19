.PHONY: test doctor smoke manifest

test:
	python -m pytest

doctor:
	python scripts/form_law_doctor.py

smoke:
	python scripts/run_tabular_smoke.py --out runs/tabular_smoke
	python scripts/result_gate.py --run-dir runs/tabular_smoke

manifest:
	python scripts/release_manifest.py --out RELEASE_MANIFEST_SHA256.txt
