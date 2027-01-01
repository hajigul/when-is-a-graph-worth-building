"""Turns the sweep into an interpretable decision rule.

The unit of decision is a (condition, question type) cell, because the practical
question is not "is GraphRAG better" but "is it better for the kind of questions I
get, on a corpus like mine, with a graph as good as the one I can build".

The fitted tree is exported as plain JSON and evaluated by a few lines of Python,
so serving it needs no pickle and no scikit-learn version match.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from graphdecide.analysis.stats import COST_ORDER, recommend_system

# Features offered to the tree. All are things a user can estimate about their own
# deployment before building anything.
FEATURES = [
    "required_hops",
    "is_aggregation",
    "is_set",
    "is_negation",
    "is_comparison",
    "dispersion",
    "log_corpus_size",
    "graph_precision",
    "graph_recall",
    "max_hops",
]

QTYPE_HOPS = {
    "single_hop": 1,
    "two_hop": 2,
    "three_hop": 3,
    "set_list": 1,
    "aggregation_count": 1,
    "comparison": 2,
    "negation": 1,
}


def qtype_features(qtype: str) -> dict[str, float]:
    return {
        "required_hops": float(QTYPE_HOPS.get(qtype, 1)),
        "is_aggregation": float(qtype == "aggregation_count"),
        "is_set": float(qtype == "set_list"),
        "is_negation": float(qtype == "negation"),
        "is_comparison": float(qtype == "comparison"),
    }


def build_decision_table(
    rows: pd.DataFrame, metric: str = "answerable", seed: int = 0
) -> pd.DataFrame:
    """One row per (condition, question type) with per-system scores and a label."""
    out: list[dict[str, Any]] = []
    key = "pooled_condition" if "pooled_condition" in rows.columns else "condition"
    for (condition, qtype), cell in rows.groupby([key, "qtype"], sort=True):
        # Index by (seed, question) so replicates of the same world add paired
        # observations instead of being averaged away.
        index = ["seed", "question_id"] if "seed" in cell.columns else ["question_id"]
        pivot = cell.pivot_table(
            index=index, columns="system", values=metric, aggfunc="mean"
        ).dropna()
        if pivot.empty:
            continue
        scores = {system: pivot[system].to_numpy() for system in pivot.columns}
        verdict = recommend_system(scores, seed=seed)
        first = cell.iloc[0]
        record = {
            "condition": condition,
            "qtype": qtype,
            "n_questions": len(pivot),
            "dispersion": float(first["dispersion"]),
            "corpus_size": int(first["corpus_size"]),
            "log_corpus_size": float(np.log10(first["corpus_size"])),
            "graph_precision": float(first["graph_precision"]),
            "graph_recall": float(first["graph_recall"]),
            "graph_source": first["graph_source"],
            "variant": first.get("variant", first["graph_source"]),
            "max_hops": int(first["max_hops"]),
            "recommended": verdict["recommended"],
            "best": verdict["best"],
            "ties": "|".join(verdict["ties"]),
        }
        record.update(qtype_features(qtype))
        for system in COST_ORDER:
            record[f"score_{system}"] = verdict["means"].get(system, np.nan)
        for system in COST_ORDER:
            sub = cell[cell["system"] == system]
            record[f"tokens_{system}"] = float(sub["context_tokens"].mean()) if len(sub) else np.nan
            record[f"latency_{system}"] = float(sub["latency_ms"].mean()) if len(sub) else np.nan
        out.append(record)
    return pd.DataFrame(out)


def fit_rule(
    table: pd.DataFrame,
    max_depth: int = 4,
    min_samples_leaf: int = 20,
    seed: int = 0,
    class_weight: str | None = None,
) -> dict[str, Any]:
    """Fit a small decision tree and export it as JSON, with honest accuracy."""
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier, export_text

    table = table.dropna(subset=["recommended"])
    X = table[FEATURES].to_numpy(dtype=float)
    y = table["recommended"].to_numpy()

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
    )

    def grouped_cv(group_col: str) -> dict[str, float]:
        """Accuracy with whole groups held out.

        Both raw and balanced accuracy are reported, because the labels are heavily
        imbalanced and the two tell different stories. Neither is the headline:
        `evaluate_policies` measures what following the rule actually yields.
        """
        empty = {"accuracy": float("nan"), "accuracy_std": float("nan"),
                 "balanced_accuracy": float("nan"), "balanced_accuracy_std": float("nan"),
                 "n_groups": 0}
        if group_col not in table.columns:
            return empty
        g = table[group_col].to_numpy()
        n_groups = len(np.unique(g))
        if n_groups < 2:
            return empty
        cv = GroupKFold(n_splits=min(n_groups, 3))
        acc = cross_val_score(clf, X, y, groups=g, cv=cv, scoring="accuracy")
        bal = cross_val_score(clf, X, y, groups=g, cv=cv, scoring="balanced_accuracy")
        return {
            "accuracy": float(acc.mean()),
            "accuracy_std": float(acc.std()),
            "balanced_accuracy": float(bal.mean()),
            "balanced_accuracy_std": float(bal.std()),
            "n_groups": int(n_groups),
        }

    cv = {
        "unseen_graph_regime": grouped_cv("variant"),
        "unseen_corpus_scale": grouped_cv("corpus_size"),
        "unseen_dispersion": grouped_cv("dispersion"),
    }
    clf.fit(X, y)

    majority = float(pd.Series(y).value_counts(normalize=True).max())
    n_classes = len(set(y))
    return {
        "features": FEATURES,
        "classes": list(clf.classes_),
        "tree": _tree_to_dict(clf, FEATURES),
        "rules_text": export_text(clf, feature_names=FEATURES, max_depth=max_depth),
        "cv": cv,
        "baselines": {
            "majority_accuracy": majority,
            "chance_balanced_accuracy": 1.0 / n_classes if n_classes else float("nan"),
        },
        "train_accuracy": float(clf.score(X, y)),
        "class_weight": class_weight,
        "policy_evaluation": evaluate_policies(
            table, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            seed=seed, class_weight=class_weight,
        ),
        "majority_baseline": majority,
        "n_cells": int(len(table)),
        "label_distribution": table["recommended"].value_counts().to_dict(),
    }


def _tree_to_dict(clf, feature_names: list[str]) -> dict[str, Any]:
    t = clf.tree_
    classes = list(clf.classes_)

    def node(i: int) -> dict[str, Any]:
        if t.children_left[i] == -1:
            counts = t.value[i][0]
            total = float(counts.sum()) or 1.0
            return {
                "leaf": True,
                "prediction": classes[int(np.argmax(counts))],
                "confidence": round(float(counts.max() / total), 3),
                "support": int(t.n_node_samples[i]),
                "distribution": {c: round(float(v / total), 3) for c, v in zip(classes, counts, strict=True)},
            }
        return {
            "leaf": False,
            "feature": feature_names[t.feature[i]],
            "threshold": round(float(t.threshold[i]), 4),
            "left": node(int(t.children_left[i])),
            "right": node(int(t.children_right[i])),
        }

    return node(0)


def predict_rule(tree: dict[str, Any], features: dict[str, float]) -> dict[str, Any]:
    """Walk the exported tree, returning the prediction and the path taken."""
    node = tree
    path: list[str] = []
    while not node["leaf"]:
        name = node["feature"]
        value = float(features.get(name, 0.0))
        if value <= node["threshold"]:
            path.append(f"{name} <= {node['threshold']}")
            node = node["left"]
        else:
            path.append(f"{name} > {node['threshold']}")
            node = node["right"]
    return {
        "prediction": node["prediction"],
        "confidence": node["confidence"],
        "support": node["support"],
        "distribution": node["distribution"],
        "path": path,
    }


def save_rule(rule: dict[str, Any], table: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(rule)
    payload["evidence"] = json.loads(table.to_json(orient="records"))
    path.write_text(json.dumps(payload, indent=1))


# --------------------------------------------------------------- policy value
def evaluate_policies(
    table: pd.DataFrame,
    max_depth: int = 4,
    min_samples_leaf: int = 20,
    seed: int = 0,
    class_weight: str | None = "balanced",
    fallback: str = "vector",
) -> dict[str, Any]:
    """Score the rule as a policy, not as a classifier.

    Classification accuracy answers the wrong question. What matters is what you
    get by following the rule: how often the chosen system is adequate, and what
    it costs. Predictions are made with whole graph-quality regimes held out, so
    no cell is scored by a tree that saw its own regime.

    Policies compared: always one system, the rule, and an oracle that picks the
    best system for every cell (an unreachable ceiling).
    """
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.tree import DecisionTreeClassifier

    table = table.dropna(subset=["recommended"]).copy()
    X = table[FEATURES].to_numpy(dtype=float)
    y = table["recommended"].to_numpy()
    groups = table["variant"].to_numpy() if "variant" in table else table["qtype"].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return {}

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
    )
    predictions = cross_val_predict(
        clf, X, y, groups=groups, cv=GroupKFold(n_splits=min(n_groups, 3))
    )
    table["predicted"] = predictions

    systems = [s for s in COST_ORDER if f"score_{s}" in table.columns]

    def value(choice: pd.Series) -> dict[str, float]:
        picked = choice.where(choice.isin(systems), fallback)
        scores = np.array(
            [table.iloc[i][f"score_{picked.iloc[i]}"] for i in range(len(table))], dtype=float
        )
        tokens = np.array(
            [table.iloc[i][f"tokens_{picked.iloc[i]}"] for i in range(len(table))], dtype=float
        )
        needs_graph = np.array(
            [picked.iloc[i] in ("graph", "hybrid") for i in range(len(table))], dtype=float
        )
        return {
            "answerability": round(float(np.nanmean(scores)), 4),
            "context_tokens": round(float(np.nanmean(tokens)), 1),
            "share_needing_graph": round(float(needs_graph.mean()), 4),
        }

    best_choice = table[[f"score_{s}" for s in systems]].idxmax(axis=1).str.replace("score_", "")
    policies = {f"always_{s}": value(pd.Series([s] * len(table), index=table.index))
                for s in systems}
    policies["rule"] = value(table["predicted"])
    policies["oracle_best"] = value(best_choice)
    policies["labelled_target"] = value(table["recommended"])

    baseline = policies.get("always_graph", {})
    for row in policies.values():
        row["answerability_vs_always_graph"] = round(
            row["answerability"] - baseline.get("answerability", 0.0), 4
        )
        row["graph_builds_avoided"] = round(
            baseline.get("share_needing_graph", 1.0) - row["share_needing_graph"], 4
        )
    return {"class_weight": class_weight, "fallback": fallback, "policies": policies}
