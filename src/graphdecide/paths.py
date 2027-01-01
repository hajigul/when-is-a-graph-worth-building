"""Where run artefacts live, and how to find them.

Measurement rows are written gzipped: a full sweep is about 64 MB of JSON lines
and under 2 MB compressed, which is the difference between a repository you can
clone and one you cannot. pandas reads either form, so nothing else changes.
"""

from __future__ import annotations

from pathlib import Path


def rows_path(results_dir: str | Path, name: str, for_writing: bool = False) -> Path:
    """Resolve the measurements file, preferring the compressed form."""
    results_dir = Path(results_dir)
    gz = results_dir / f"{name}_rows.jsonl.gz"
    plain = results_dir / f"{name}_rows.jsonl"
    if for_writing:
        return gz
    if gz.exists():
        return gz
    return plain


def conditions_path(results_dir: str | Path, name: str) -> Path:
    return Path(results_dir) / f"{name}_conditions.json"


def rule_path(results_dir: str | Path, name: str) -> Path:
    return Path(results_dir) / f"{name}_rule.json"
