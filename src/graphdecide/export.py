"""Builds a single self-contained HTML page.

The served app and this export share one front end. The only difference is a
data blob inlined into the page: the benchmark results, the fitted rule and a
selection of pre-run questions. That makes the page openable by double-click,
e-mailable and hostable as a static file, with no Python, no install and no
network, while the tour, the charts and the advisor keep working for real rather
than as screenshots.

What it cannot do is run a new retrieval, so the playground is limited to the
questions baked in and the bring-your-own-data tab is disabled. Both say so.
"""

from __future__ import annotations

import json
from datetime import date
from itertools import product
from pathlib import Path
from typing import Any

from graphdecide import __version__
from graphdecide.analysis.summary import results_payload
from graphdecide.api.service import get_scenario, run_playground
from graphdecide.paths import rule_path

STATIC = Path(__file__).parent / "api" / "static"

# Which toggles the offline playground offers. Every combination is pre-run, so
# the page never shows a dead control.
DISPERSIONS = ("scattered", "colocated")
GRAPHS = ("extracted", "perfect", "damaged")
HOPS = (2, 3)

# Fields the client needs for the advisor's nearest-neighbour lookup. The rest of
# each evidence row is dropped to keep the page small.
EVIDENCE_FIELDS = [
    "qtype", "dispersion", "log_corpus_size", "graph_precision", "graph_recall",
    "max_hops", "recommended",
    *[f"score_{s}" for s in ("bm25", "vector", "graph", "hybrid")],
    *[f"tokens_{s}" for s in ("bm25", "vector", "graph", "hybrid")],
]

# Enough to show what each system retrieved and why it succeeded or failed,
# without carrying the whole corpus in the page.
MAX_PASSAGES = 4
MAX_PASSAGE_CHARS = 240
MAX_FACTS = 12


def _trim_run(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    systems = []
    for s in payload["systems"]:
        trace = s.get("trace", {})
        systems.append(
            {
                **{k: v for k, v in s.items() if k not in ("passages", "facts", "trace")},
                "passages": [
                    {**p, "text": p["text"][:MAX_PASSAGE_CHARS]}
                    for p in s["passages"][:MAX_PASSAGES]
                ],
                "facts": s.get("facts", [])[:MAX_FACTS],
                "trace": {
                    k: trace[k]
                    for k in ("seeds", "relations", "relation_complete")
                    if k in trace
                },
            }
        )
    out["systems"] = systems
    return out


def _pick_questions(questions: list[dict], per_type: int) -> list[dict]:
    """A spread across question types, so every type can be demonstrated."""
    by_type: dict[str, list[dict]] = {}
    for q in questions:
        by_type.setdefault(q["qtype"], []).append(q)
    picked: list[dict] = []
    for group in by_type.values():
        picked.extend(group[:per_type])
    return picked


def build_payload(
    results_dir: str | Path,
    name: str = "main",
    per_type: int = 2,
    corpus_size: int = 400,
    progress=None,
) -> dict[str, Any]:
    results = results_payload(results_dir, name)

    rule_file = rule_path(results_dir, name)
    if not rule_file.exists():
        raise FileNotFoundError(f"no fitted rule at {rule_file}; run `graphdecide fit` first")
    rule_raw = json.loads(rule_file.read_text())
    rule = {
        "features": rule_raw["features"],
        "tree": rule_raw["tree"],
        "rules_text": rule_raw.get("rules_text", ""),
        "evidence": [
            {k: row.get(k) for k in EVIDENCE_FIELDS} for row in rule_raw.get("evidence", [])
        ],
    }

    scenarios: dict[str, Any] = {}
    runs: dict[str, Any] = {}
    chosen: dict[str, list[dict]] = {}

    for dispersion, graph in product(DISPERSIONS, GRAPHS):
        scenario = get_scenario(dispersion, graph, corpus_size, HOPS[0])
        questions = [
            {
                "id": q.id, "qtype": q.qtype, "text": q.text, "answers": q.answers,
                "hops": q.hops, "n_gold_chunks": len(q.gold_chunks),
            }
            for q in scenario.corpus.questions
        ]
        picked_ids = {q["id"] for q in chosen.get(dispersion, _pick_questions(questions, per_type))}
        scenarios[f"{dispersion}|{graph}"] = {
            "scenario": {
                "n_chunks": len(scenario.corpus.chunks),
                "n_facts": len(scenario.corpus.triples),
                "graph_precision": scenario.quality["precision"],
                "graph_recall": scenario.quality["recall"],
                "graph": scenario.graph_stats,
            },
            # Only the questions that get pre-run are shipped: the rest would be
            # dead options in the offline picker.
            "questions": [q for q in questions if q["id"] in picked_ids],
        }
        chosen.setdefault(dispersion, _pick_questions(questions, per_type))

    for dispersion, graph, hops in product(DISPERSIONS, GRAPHS, HOPS):
        scenario = get_scenario(dispersion, graph, corpus_size, hops)
        by_id = {q.id: q for q in scenario.corpus.questions}
        key = f"{dispersion}|{graph}|{hops}"
        runs[key] = {}
        for q in chosen[dispersion]:
            gold = by_id.get(q["id"])
            if gold is None:
                continue
            payload = run_playground(gold.text, scenario, gold, hops)
            payload["question"] = {
                "text": gold.text, "qtype": gold.qtype,
                "answers": gold.answers, "hops": gold.hops,
            }
            runs[key][q["id"]] = _trim_run(payload)
        if progress:
            progress(f"  pre-ran {len(runs[key])} questions for {key}")

    return {
        "generated": date.today().isoformat(),
        "version": __version__,
        "run": name,
        "results": results,
        "rule": rule,
        "scenarios": scenarios,
        "runs": runs,
    }


def export_html(
    results_dir: str | Path = "results",
    name: str = "main",
    out_path: str | Path = "Demo.html",
    per_type: int = 2,
    progress=None,
) -> Path:
    payload = build_payload(results_dir, name, per_type=per_type, progress=progress)

    html = (STATIC / "index.html").read_text()
    app_js = (STATIC / "app.js").read_text()
    style = (STATIC / "style.css").read_text()

    # `</script>` inside the data would end the tag early.
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    html = html.replace(
        '<link rel="stylesheet" href="/static/style.css">',
        f"<style>\n{style}\n</style>",
    )
    html = html.replace(
        '<script src="/static/app.js"></script>',
        f"<script>window.__GD__ = {blob};</script>\n<script>\n{app_js}\n</script>",
    )
    html = html.replace(
        "<title>Should I GraphRAG?</title>",
        "<title>Should I GraphRAG? — standalone</title>",
    )

    out = Path(out_path)
    out.write_text(html)
    return out
