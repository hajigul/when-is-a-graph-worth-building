"""The summary payload behind both the live API and the standalone export.

Keeping one implementation means the offline page cannot drift from the served
app: the same numbers are computed the same way in both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from graphdecide.paths import rows_path, rule_path

SUMMARY_METRICS = [
    "answerable", "fact_recall", "chunk_sufficiency", "context_tokens", "latency_ms",
]


def pivot_by(rows: pd.DataFrame, index: str, bin_to: float | None = None) -> dict[str, Any]:
    """Mean answerability by one factor.

    Continuous factors are binned first: graph precision takes a slightly
    different value in almost every condition, and an unbinned axis is unreadable.
    """
    key = rows[index]
    if bin_to:
        key = ((key / bin_to).round() * bin_to).round(3)
    table = rows.pivot_table(index=key, columns="system", values="answerable")
    return {
        "index": [str(i) for i in table.index],
        "series": {c: [round(float(v), 4) for v in table[c]] for c in table.columns},
    }


def results_payload(results_dir: str | Path, name: str = "main") -> dict[str, Any]:
    """Everything the Evidence tab and the guided tour need."""
    path = rows_path(results_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"no results at {path}; run `graphdecide run` first")
    rows = pd.read_json(path, lines=True)

    summary = rows.groupby("system")[SUMMARY_METRICS].mean().round(4)
    rule_file = rule_path(results_dir, name)
    rule = json.loads(rule_file.read_text()) if rule_file.exists() else {}

    return {
        "n_rows": int(len(rows)),
        "n_conditions": int(rows["condition"].nunique()),
        "summary": summary.to_dict(orient="index"),
        "by_qtype": pivot_by(rows, "qtype"),
        "by_precision": pivot_by(rows, "graph_precision", bin_to=0.05),
        "by_dispersion": pivot_by(rows, "dispersion"),
        "by_corpus_size": pivot_by(rows, "corpus_size"),
        "rules_text": rule.get("rules_text", ""),
        "policies": rule.get("policy_evaluation", {}).get("policies", {}),
        "cv": rule.get("cv", {}),
        "baselines": rule.get("baselines", {}),
        "label_distribution": rule.get("label_distribution", {}),
    }
