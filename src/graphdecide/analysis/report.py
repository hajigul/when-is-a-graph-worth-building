"""Writes RESULTS.md: the tables, the figures and the fitted rule."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from graphdecide.analysis import figures
from graphdecide.analysis.decision import build_decision_table, fit_rule, save_rule
from graphdecide.analysis.stats import COST_ORDER, paired_bootstrap
from graphdecide.paths import conditions_path, rows_path, rule_path

METRICS = ["answerable", "fact_recall", "chunk_sufficiency", "context_tokens", "latency_ms"]


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: floatfmt.format(v) if pd.notna(v) else "-")
    header = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "| " + " | ".join(["---"] * (len(df.columns) + 1)) + " |"
    lines = [header, sep]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def write_report(results_dir: Path, name: str = "main") -> Path:
    rows = pd.read_json(rows_path(results_dir, name), lines=True)
    conditions = json.loads(conditions_path(results_dir, name).read_text())

    table = build_decision_table(rows)
    rule = fit_rule(table)
    save_rule(rule, table, rule_path(results_dir, name))
    table.to_csv(results_dir / f"{name}_decision_table.csv", index=False)

    fig_dir = results_dir / "figures"
    figures.make_all(rows, table, fig_dir)

    systems = [s for s in COST_ORDER if s in set(rows["system"])]
    overall = rows.pivot_table(index="system", values=METRICS, aggfunc="mean").reindex(systems)
    overall.index.name = "system"

    by_type = rows.pivot_table(index="qtype", columns="system", values="answerable")[systems]
    by_type.index.name = "question type"
    by_quality = rows.pivot_table(
        index="graph_source", columns="system", values="answerable"
    )[systems]
    by_quality.index.name = "graph source"
    by_precision = rows.pivot_table(
        index=rows["graph_precision"].round(2), columns="system", values="answerable"
    )[systems]
    by_precision.index.name = "graph precision"
    by_dispersion = rows.pivot_table(
        index="dispersion", columns="system", values="answerable"
    )[systems]
    by_dispersion.index.name = "dispersion"
    by_hops = rows[rows.system.isin(["graph", "hybrid"])].pivot_table(
        index="hops", columns="max_hops", values="answerable"
    )
    by_hops.index.name = "question hops"
    by_hops_table = _md_table(by_hops)

    graph_rows = rows[(rows["system"] == "graph") & rows.get("graph_fact_reach").notna()] \
        if "graph_fact_reach" in rows.columns else rows.iloc[0:0]
    if len(graph_rows):
        bottleneck = graph_rows.pivot_table(
            index="hops",
            values=["graph_fact_reach", "graph_fact_kept", "answerable", "fact_recall"],
        )[["graph_fact_reach", "graph_fact_kept", "answerable", "fact_recall"]]
        bottleneck.columns = [
            "reached by traversal", "kept after ranking", "answerable",
            "recoverable from whole context",
        ]
        bottleneck.index.name = "question hops"
        bottleneck_table = _md_table(bottleneck)
    else:
        bottleneck_table = "_no graph-reach measurements in this run_"

    # Paired tests against the vector baseline, on matched questions.
    tests = []
    pivot = rows.pivot_table(index=["condition", "question_id"], columns="system",
                             values="answerable")
    for system in systems:
        if system == "vector" or system not in pivot:
            continue
        pair = pivot[[system, "vector"]].dropna()
        result = paired_bootstrap(pair[system].to_numpy(), pair["vector"].to_numpy())
        tests.append(
            {
                "system": system,
                "mean difference": round(result["diff"], 4),
                "95% CI": f"[{result['lo']:.4f}, {result['hi']:.4f}]",
                "significant": "yes" if result["significant"] else "no",
                "n": result["n"],
            }
        )
    tests_df = pd.DataFrame(tests).set_index("system")

    counts = sorted({c["n_questions"] for c in conditions})
    questions_per_condition = (
        str(counts[0]) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"
    )
    encoder = conditions[0]["encoder"] if conditions else "unknown"
    budget = conditions[0]["context_budget"] if conditions else "unknown"
    cv_rows = []
    for held_out, scores in rule["cv"].items():
        cv_rows.append(
            {
                "held out": held_out.replace("_", " "),
                "groups": scores["n_groups"],
                "accuracy": f"{scores['accuracy']:.3f} (+/-{scores['accuracy_std']:.3f})",
                "balanced accuracy": f"{scores['balanced_accuracy']:.3f}"
                f" (+/-{scores['balanced_accuracy_std']:.3f})",
            }
        )
    cv_table = _md_table(pd.DataFrame(cv_rows).set_index("held out"))

    policies = rule.get("policy_evaluation", {}).get("policies", {})
    if policies:
        pol = pd.DataFrame(policies).T[
            ["answerability", "share_needing_graph", "answerability_vs_always_graph",
             "graph_builds_avoided"]
        ]
        pol.index.name = "policy"
        policy_table = _md_table(pol, floatfmt="{:.4f}")
    else:
        policy_table = "_not available for this run_"
    labels = rule["label_distribution"]
    share = {k: round(v / sum(labels.values()), 3) for k, v in labels.items()}

    body = f"""# Results: when is a graph worth it?

Run `{name}`: {len(conditions)} conditions, {questions_per_condition} questions each
({len(rows):,} measurements in total). Encoder `{encoder}`, context budget {budget}
tokens for every system.

The headline metric is **answerability**: whether the gold facts behind a question can be
recovered from what the retriever returned. It is generator-free, so it measures retrieval
rather than how lucky a language model got.

## Overall

{_md_table(overall)}

## By question type

![answerability by question type](figures/answerability_by_qtype.png)

{_md_table(by_type)}

## As the graph degrades, and as evidence scatters

![graph quality and dispersion](figures/quality_and_dispersion.png)

Graph precision:

{_md_table(by_precision)}

Evidence dispersion (0 = the facts of one chain sit in one passage, 1 = scattered):

{_md_table(by_dispersion)}

Graph source:

{_md_table(by_quality)}

## Where multi-hop retrieval really fails

![where multi-hop retrieval fails](figures/ranking_bottleneck.png)

A graph system can fail a question in two quite different ways: the traversal never
reaches the facts, or it reaches them and the ranker drops them before they fit the
prompt. Separating the two changes what you would fix.

{bottleneck_table}

Answerability for the graph systems by question hops (rows) and permitted traversal depth
(columns). If depth were the binding constraint, the columns would differ:

{by_hops_table}

## Is the difference real?

Paired bootstrap against the vector baseline over matched questions, 2000 resamples,
95% intervals:

{_md_table(tests_df, floatfmt="{:.4f}")}

## The decision rule

Each cell is one (condition, question type) pair. The label is the **cheapest system that
is not significantly worse than the best**, which is the choice a practitioner actually
faces: a graph has to earn the cost of building and refreshing it.

Label distribution: {labels} (shares {share})

Cross-validated with whole groups held out, so near-duplicate cells cannot leak. The tree
is fitted with balanced class weights, so balanced accuracy is the fair headline; raw
accuracy is shown beside it against the majority-class baseline.

Baselines: majority class **{rule['baselines']['majority_accuracy']:.3f}** (raw),
chance **{rule['baselines']['chance_balanced_accuracy']:.3f}** (balanced).

{cv_table}

Holding out a graph-quality regime is the demanding test: it asks whether the rule still
picks correctly for a level of graph damage it never saw while fitting.

### What following the rule actually buys

Classification accuracy answers the wrong question. This table scores each strategy by
what you get for using it, with whole graph-quality regimes held out:

{policy_table}

`oracle_best` picks the best system for every cell and is unreachable; `labelled_target`
is what perfect labelling would give. The gap between `rule` and `labelled_target` is how
much the tree loses by having to generalise from four simple features.

![recommendation map](figures/recommendation_map.png)

```
{rule['rules_text']}
```

## What the extra machinery costs

![cost and benefit](figures/cost_benefit.png)

## Limitations

- The corpus is generated, not scraped. That is what makes gold evidence exact and lets
  dispersion and graph quality be set rather than guessed, but the phrasings come from a
  fixed template set, so absolute numbers are easier than real prose. The comparisons
  between systems, not the absolute scores, are the result.
- The `oracle` graph condition is an upper bound that no extraction pipeline reaches. It
  is included to show the ceiling, and the extracted and damaged conditions are the ones
  to read for practice.
- The shipped run uses the dependency-free `lsa` encoder so results reproduce anywhere.
  A neural encoder raises vector-RAG scores; `configs/neural.yaml` re-runs the sweep with
  `bge-small` to check how much.
- Answerability assumes a perfect reader. A real model will score lower, and the gap is
  not necessarily equal across systems. The optional Ollama reader measures that directly.
- Rule-based extraction over templated text is tidier than LLM extraction over real prose,
  so the `extracted` condition is optimistic. The explicit noise conditions are the
  realistic ones.
"""
    out = results_dir / "RESULTS.md"
    out.write_text(body)
    print(f"wrote {out} and {len(list(fig_dir.glob('*.png')))} figures")
    return out
