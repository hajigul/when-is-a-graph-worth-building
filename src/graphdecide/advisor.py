"""Turns the fitted rule into an answer to a practitioner's question.

Given a description of a deployment - the mix of questions it gets, how big the
corpus is, how scattered the evidence is, and how good a graph could realistically
be built - this returns a recommendation, the expected accuracy of each option,
what each would cost per month, and the evidence rows the answer rests on.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from graphdecide.analysis.decision import FEATURES, QTYPE_HOPS, predict_rule, qtype_features
from graphdecide.analysis.stats import COST_ORDER
from graphdecide.config import CostConfig

SYSTEM_LABELS = {
    "bm25": "Keyword search only",
    "vector": "Vector RAG",
    "graph": "GraphRAG",
    "hybrid": "Hybrid (vector + graph)",
    "none": "No option tested is adequate",
}

# Scales used to normalise feature distance when matching against evidence rows.
_SCALES = {
    "dispersion": 1.0,
    "log_corpus_size": 1.5,
    "graph_precision": 1.0,
    "graph_recall": 1.0,
    "max_hops": 2.0,
}


@dataclass
class Advisor:
    rule: dict[str, Any]
    evidence: list[dict[str, Any]]

    @classmethod
    def load(cls, path: str | Path) -> Advisor:
        payload = json.loads(Path(path).read_text())
        return cls(rule=payload, evidence=payload.get("evidence", []))

    # ------------------------------------------------------------ matching
    def _nearest(self, qtype: str, feats: dict[str, float], k: int = 5) -> list[dict]:
        rows = [r for r in self.evidence if r.get("qtype") == qtype]
        if not rows:
            return []
        scored = []
        for row in rows:
            distance = 0.0
            for key, scale in _SCALES.items():
                a, b = float(feats.get(key, 0.0)), float(row.get(key, 0.0) or 0.0)
                distance += ((a - b) / scale) ** 2
            scored.append((distance, row))
        scored.sort(key=lambda dr: dr[0])
        return [row for _, row in scored[:k]]

    def _expected(self, rows: list[dict]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for system in COST_ORDER:
            scores = [r.get(f"score_{system}") for r in rows]
            tokens = [r.get(f"tokens_{system}") for r in rows]
            scores = [s for s in scores if s is not None and not _isnan(s)]
            tokens = [t for t in tokens if t is not None and not _isnan(t)]
            if scores:
                out[system] = {
                    "answerable": round(float(np.mean(scores)), 4),
                    "context_tokens": round(float(np.mean(tokens)), 1) if tokens else 0.0,
                }
        return out

    # -------------------------------------------------------------- advise
    def advise(
        self,
        question_mix: dict[str, float],
        corpus_size: int = 5000,
        dispersion: float = 0.7,
        graph_precision: float = 0.85,
        graph_recall: float = 0.80,
        max_hops: int = 2,
        cost: CostConfig | None = None,
    ) -> dict[str, Any]:
        cost = cost or CostConfig()
        total = sum(max(0.0, v) for v in question_mix.values())
        if total <= 0:
            raise ValueError("question_mix must contain at least one positive weight")
        mix = {k: max(0.0, v) / total for k, v in question_mix.items() if v > 0}

        base = {
            "dispersion": float(dispersion),
            "log_corpus_size": math.log10(max(10, corpus_size)),
            "graph_precision": float(graph_precision),
            "graph_recall": float(graph_recall),
            "max_hops": float(max_hops),
        }

        votes: dict[str, float] = {}
        per_type: list[dict[str, Any]] = []
        blended: dict[str, float] = {s: 0.0 for s in COST_ORDER}
        blended_tokens: dict[str, float] = {s: 0.0 for s in COST_ORDER}
        covered = {s: 0.0 for s in COST_ORDER}

        for qtype, weight in sorted(mix.items()):
            feats = {**base, **qtype_features(qtype)}
            vector = {name: feats.get(name, 0.0) for name in FEATURES}
            decision = predict_rule(self.rule["tree"], vector)
            neighbours = self._nearest(qtype, feats)
            expected = self._expected(neighbours)

            votes[decision["prediction"]] = votes.get(decision["prediction"], 0.0) + weight
            for system, stats in expected.items():
                blended[system] += weight * stats["answerable"]
                blended_tokens[system] += weight * stats["context_tokens"]
                covered[system] += weight

            per_type.append(
                {
                    "qtype": qtype,
                    "weight": round(weight, 4),
                    "required_hops": QTYPE_HOPS.get(qtype, 1),
                    "recommended": decision["prediction"],
                    "confidence": decision["confidence"],
                    "path": decision["path"],
                    "expected": expected,
                    "n_evidence_rows": len(neighbours),
                }
            )

        expected_overall = {
            system: round(blended[system] / covered[system], 4)
            for system in COST_ORDER
            if covered[system] > 0
        }
        expected_tokens = {
            system: round(blended_tokens[system] / covered[system], 1)
            for system in COST_ORDER
            if covered[system] > 0
        }
        recommended = max(votes, key=lambda s: (votes[s], -COST_ORDER.index(s)))
        economics = self._economics(expected_overall, expected_tokens, corpus_size, cost)

        return {
            "recommended": recommended,
            "recommended_label": SYSTEM_LABELS.get(recommended, recommended),
            "vote_share": {k: round(v, 3) for k, v in sorted(votes.items(), key=lambda kv: -kv[1])},
            "expected_answerable": expected_overall,
            "expected_context_tokens": expected_tokens,
            "economics": economics,
            "per_question_type": per_type,
            "inputs": {
                "question_mix": {k: round(v, 4) for k, v in mix.items()},
                "corpus_size": corpus_size,
                "dispersion": dispersion,
                "graph_precision": graph_precision,
                "graph_recall": graph_recall,
                "max_hops": max_hops,
            },
            "caveats": self.caveats(graph_precision, max_hops, mix),
        }

    # ------------------------------------------------------------ economics
    def _economics(
        self,
        expected: dict[str, float],
        tokens: dict[str, float],
        corpus_size: int,
        cost: CostConfig,
    ) -> dict[str, Any]:
        build_usd = (
            corpus_size * cost.extraction_tokens_per_chunk / 1000.0
            * cost.usd_per_1k_extraction_tokens
        )
        rows = {}
        for system, score in expected.items():
            monthly_query = (
                tokens.get(system, 0.0) / 1000.0
                * cost.usd_per_1k_context_tokens
                * cost.monthly_queries
            )
            rows[system] = {
                "graph_build_usd": round(build_usd, 2) if system in ("graph", "hybrid") else 0.0,
                "monthly_query_usd": round(monthly_query, 2),
                "monthly_total_usd": round(
                    monthly_query + (build_usd if system in ("graph", "hybrid") else 0.0), 2
                ),
                "expected_answerable": score,
            }
        baseline = "vector" if "vector" in rows else next(iter(rows), None)
        if baseline:
            for row in rows.values():
                row["gain_over_vector"] = round(
                    row["expected_answerable"] - rows[baseline]["expected_answerable"], 4
                )
                extra = row["monthly_total_usd"] - rows[baseline]["monthly_total_usd"]
                row["extra_monthly_usd"] = round(extra, 2)
                row["usd_per_point_gained"] = (
                    round(extra / (row["gain_over_vector"] * 100), 2)
                    if row["gain_over_vector"] > 0.0001 and extra > 0
                    else None
                )
        return {
            "assumptions": {
                "monthly_queries": cost.monthly_queries,
                "usd_per_1k_context_tokens": cost.usd_per_1k_context_tokens,
                "extraction_tokens_per_chunk": cost.extraction_tokens_per_chunk,
                "note": "The graph build cost is charged once per month, assuming a monthly "
                "re-extraction of the whole corpus. Incremental updates cost less.",
            },
            "systems": rows,
        }

    # -------------------------------------------------------------- caveats
    def caveats(self, graph_precision: float, max_hops: int, mix: dict[str, float]) -> list[str]:
        out: list[str] = []
        deepest = max((QTYPE_HOPS.get(q, 1) for q in mix), default=1)
        if deepest > max_hops:
            out.append(
                f"Some of your questions need {deepest} hops but traversal is capped at "
                f"{max_hops}. A graph cannot answer them at this depth; raise the depth "
                f"or expect the graph to lose on those."
            )
        if graph_precision >= 0.99:
            out.append(
                "A graph precision of 1.0 is an upper bound, not something an extraction "
                "pipeline reaches. Re-run with the precision you actually measure."
            )
        if graph_precision < 0.7:
            out.append(
                "Below roughly 0.7 precision the graph tends to mislead rather than help; "
                "fixing extraction matters more than choosing a retriever."
            )
        unseen = [q for q in mix if q not in QTYPE_HOPS]
        if unseen:
            out.append(f"No benchmark evidence for question types: {', '.join(sorted(unseen))}.")
        return out


def _isnan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True
