"""Result checking and reporting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_csv_checked(path, required_columns: Optional[Iterable[str]] = None, min_rows: int = 1) -> pd.DataFrame:
    """Load a CSV and validate minimum shape/columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    df = pd.read_csv(path)
    if len(df) < min_rows:
        raise ValueError(f"{path} has {len(df)} rows; expected at least {min_rows}.")
    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def write_markdown_summary(path, title: str, sections: Dict[str, str]) -> None:
    """Write a small Markdown report from named sections."""
    path = Path(path)
    ensure_dir(path.parent)
    lines = [f"# {title}", ""]
    for heading, body in sections.items():
        lines.extend([f"## {heading}", "", body.strip(), ""])
    path.write_text("\n".join(lines), encoding="utf-8")
