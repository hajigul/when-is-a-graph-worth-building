"""Paired bootstrap comparisons and tie detection.

Systems are compared on the same questions, so the comparison is paired: the
statistic resampled is the per-question difference. A difference counts only when
its 95% interval excludes zero. Without that test a sweep this size produces a
long list of wins that are really noise, which is how contradictory GraphRAG
results get published.
"""

from __future__ import annotations

import numpy as np

# Cheapest first. A graph costs an extraction pass over the corpus to build and
# keep fresh, so it has to earn its place against a plain index.
COST_ORDER = ("bm25", "vector", "graph", "hybrid")


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Bootstrap the mean of (a - b) over paired observations."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "significant": 0.0, "n": 0}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "diff": float(diff.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "significant": float(lo > 0 or hi < 0),
        "n": int(diff.size),
    }


def recommend_system(
    scores: dict[str, np.ndarray],
    seed: int = 0,
    n_resamples: int = 1000,
    cost_order: tuple[str, ...] = COST_ORDER,
    floor: float = 0.25,
) -> dict:
    """Pick the cheapest system that is not significantly worse than the best.

    This is the decision a practitioner actually faces. Reporting only the
    top-scoring system hides the common case where a graph wins by an amount too
    small to justify building and maintaining one.
    """
    present = [s for s in cost_order if s in scores and len(scores[s])]
    if not present:
        return {"recommended": None, "best": None, "means": {}, "ties": []}
    means = {s: float(np.mean(scores[s])) for s in present}
    best = max(means, key=lambda s: means[s])

    # When even the best option fails most of the time, the honest label is that
    # no retriever on test is adequate, not that the cheapest one "won" a tie
    # between four systems that all fail.
    if means[best] < floor:
        return {
            "recommended": "none",
            "best": best,
            "means": {k: round(v, 4) for k, v in means.items()},
            "ties": [],
            "margin_over_cheapest": None,
        }

    ties = []
    for system in present:
        if system == best:
            ties.append(system)
            continue
        test = paired_bootstrap(scores[best], scores[system], n_resamples=n_resamples, seed=seed)
        # Not significantly worse than the best counts as a tie.
        if not test["significant"]:
            ties.append(system)

    recommended = min(ties, key=lambda s: cost_order.index(s))
    return {
        "recommended": recommended,
        "best": best,
        "means": {k: round(v, 4) for k, v in means.items()},
        "ties": ties,
        "margin_over_cheapest": round(means[best] - means[cost_order[0]], 4)
        if cost_order[0] in means
        else None,
    }
