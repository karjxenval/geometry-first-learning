# GitHub upload checklist

```bat
git init
git add .
git commit -m "Initial Form-Law Learning research software release"
git branch -M main
git remote add origin https://github.com/<your-user>/form-law-learning.git
git push -u origin main
```

After verifying a smoke run:

```bat
python -m pytest
python scriptsun_tabular_smoke.py --out runs	abular_smoke
python scriptsesult_gate.py --run-dir runs	abular_smoke
python scriptselease_manifest.py --out RELEASE_MANIFEST_SHA256.txt
git add .
git commit -m "Add verified smoke results and release manifest"
git tag -a v0.1.0 -m "Form-Law Learning v0.1.0"
git push origin main --tags
```
