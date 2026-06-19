import py_compile
from pathlib import Path


def test_lightweight_scripts_compile():
    root = Path(__file__).resolve().parents[1]
    for rel in [
        "scripts/form_law_doctor.py",
        "scripts/result_gate.py",
        "scripts/release_manifest.py",
        "scripts/make_concept_figures.py",
        "scripts/plot_results.py",
        "scripts/run_tabular_smoke.py",
    ]:
        py_compile.compile(str(root / rel), doraise=True)
