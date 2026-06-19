#!/usr/bin/env python3
"""Create a SHA256 release manifest for scripts, package files, docs, and tests."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

DEFAULT_PATTERNS = [
    "src/**/*.py", "scripts/*.py", "examples/*.py", "tests/*.py",
    "docs/*.md", "*.md", "*.toml", "*.yml", "*.txt"
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="RELEASE_MANIFEST_SHA256.txt")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    rows = []
    for pattern in DEFAULT_PATTERNS:
        for p in sorted(root.glob(pattern)):
            if p.is_file() and ".git" not in p.parts:
                rows.append((sha256(p), p.relative_to(root).as_posix()))
    out = root / args.out
    out.write_text("\n".join(f"{h}  {p}" for h, p in rows) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out} with {len(rows)} files.")


if __name__ == "__main__":
    main()
