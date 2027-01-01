# When Is a Graph Worth Building?

**A controlled benchmark for deciding when a knowledge graph is worth building for
retrieval — and a decision rule you can apply to your own deployment.**

[![CI](https://github.com/hajigul/when-is-a-graph-worth-building/actions/workflows/ci.yml/badge.svg)](https://github.com/hajigul/when-is-a-graph-worth-building/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-71%20passing-brightgreen.svg)](tests)

GraphRAG is widely reported to beat vector RAG, and widely reported to lose to it.
**Both are true at the same time**, and which one you see depends on properties of
your task that nobody measures.

<p align="center">
  <img src="figures/contradiction.png" width="460" alt="Vector RAG answers 94% of counting questions and 11% of two-step joins; GraphRAG answers 80% and 86%.">
</p>

Inside a single benchmark, under an identical token budget, vector retrieval answers
**94%** of counting questions and **11%** of two-step joins. GraphRAG answers **80%**
and **86%**. A benchmark weighted toward either question type produces a confident
headline in the opposite direction.

This project stops treating that as noise. Evidence dispersion and graph quality
become **dials instead of accidents**, so their effect can be measured causally
rather than inferred from whichever corpus someone happened to pick.

---

## Table of contents

- [The 60-second version](#the-60-second-version)
- [Try it](#try-it)
- [Key findings](#key-findings)
- [How it works](#how-it-works)
- [Reproducing the paper](#reproducing-the-paper)
- [Using the advisor on your own corpus](#using-the-advisor-on-your-own-corpus)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Citation](#citation)

---

## The 60-second version

**216 conditions × 102 questions × 4 retrievers = 88,128 measurements**, every system
capped at the same 1,200-token context so nobody wins by reading more.

| System | Answerable | Fact recall | Context tokens | Latency |
|---|---|---|---|---|
| BM25 | 0.375 | 0.614 | 1168.7 | 1.31 ms |
| Vector RAG | 0.379 | 0.622 | 1168.5 | 1.69 ms |
| GraphRAG | 0.740 | 0.895 | 1163.3 | 1.04 ms |
| **Hybrid** | **0.787** | **0.917** | 1171.9 | 4.41 ms |

That aggregate is also close to meaningless on its own — it is an average over a
question mix we chose. The rest of this README is about why.

The headline metric is **answerability**: whether the gold facts behind a question
can be recovered from what the retriever returned. It is *generator-free*, so it
measures retrieval rather than how lucky a language model got.

---

## Try it

**Just look at it — no install.** Download the repo and double-click **`Demo.html`**.
One self-contained file: no Python, no network, no build step. The guided tour, the
charts, the advisor and a set of pre-run questions all work offline.

**Run it for real.** On macOS, double-click **`Start.command`**. It builds its own
Python environment inside the folder, verifies everything works, and opens the full
app in your browser, where you can run any question and score your own corpus.

Everywhere else:

```bash
git clone https://github.com/hajigul/when-is-a-graph-worth-building
cd when-is-a-graph-worth-building
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 71 tests
graphdecide serve               # http://localhost:8000
```

With Docker:

```bash
docker compose up
```

---

## Key findings

### 1. Question type beats system choice

<p align="center"><img src="figures/by_qtype.png" width="760" alt="Answerability by question type for all four systems."></p>

The spread *within* a single system (0.000 to 0.944 for vector RAG) is larger than
the spread *between* systems on any one question type.

| Question type | BM25 | Vector | Graph | Hybrid |
|---|---|---|---|---|
| single_hop | 0.833 | 0.795 | 0.958 | **0.980** |
| two_hop | 0.163 | 0.111 | **0.861** | 0.844 |
| three_hop | 0.035 | 0.035 | 0.185 | **0.351** |
| set_list | 0.125 | 0.240 | 0.730 | **0.783** |
| aggregation_count | 0.924 | 0.944 | 0.797 | **0.956** |
| comparison | 0.313 | 0.292 | 0.875 | **0.879** |
| negation | 0.000 | 0.000 | **0.833** | 0.599 |

**Negation is the cleanest separation.** Both passage retrievers score exactly zero;
GraphRAG scores 0.833. Answering *"which projects do not use technology X"* requires
establishing the **absence** of a fact, and absence is not retrievable from passages.
Note that hybrid *loses* to pure GraphRAG here — fusing passage rankings into a fixed
budget displaces exactly the complete relation sweep that negation depends on.

Paired bootstrap confirms the reversal is not sampling noise — all seven differences
are significant, and the sign flips:

<p align="center"><img src="figures/bootstrap_forest.png" width="470" alt="Paired bootstrap of GraphRAG minus vector RAG by question type."></p>

### 2. Missing edges cost about twice what wrong edges cost

<p align="center"><img src="figures/damage_modes.png" width="470" alt="GraphRAG under three graph damage modes."></p>

| Variant | Precision | Recall | Gold passages found | Answerable |
|---|---|---|---|---|
| oracle | 1.000 | 1.000 | — | 0.869 |
| extracted | 0.963 | 0.963 | 0.899 | 0.870 |
| corrupt 15% | 0.829 | 0.827 | 0.881 | 0.769 |
| corrupt 30% | 0.668 | 0.663 | 0.857 | 0.686 |
| merge 10% | 0.797 | 0.781 | 0.884 | 0.811 |
| **drop 30%** | 0.965 | 0.673 | 0.727 | **0.436** |

At *matched recall* (0.663 vs 0.673), corrupting edges leaves answerability at 0.686
while dropping them leaves 0.436.

**The mechanism:** a GraphRAG system uses its graph for two jobs — as a *source of
facts*, and as an *index into the passages* that state them. A corrupted edge keeps
its provenance pointer, so it still leads to a real passage about the right subject,
which usually contains the correct fact in prose. A deleted edge points nowhere.

**Practical consequence: buy extraction recall before precision.** An extractor that
proposes a questionable edge with a correct provenance pointer beats one that stays
silent.

### 3. Multi-hop failure is a ranking problem, not a traversal problem

<p align="center"><img src="figures/bottleneck.png" width="470" alt="GraphRAG decomposed into reach and ranking by hop count."></p>

| Hops | Reached by traversal | Kept after ranking | Answerable |
|---|---|---|---|
| 1 | 0.853 | 0.853 | 0.829 |
| 2 | 0.851 | 0.837 | 0.868 |
| 3 | 0.826 | **0.578** | **0.185** |

Reach is essentially flat across hop counts. What collapses is *survival*.

On an **oracle graph**, three-hop questions have reach **1.000** at both traversal
depths — every gold fact is found, by construction — yet only 0.655–0.773 survive
ranking, and answerability is 0.208–0.236. With a perfect graph and complete
traversal, five-sixths of three-hop questions still fail.

A three-hop chain's intermediate entities pull in their whole neighbourhoods, so the
candidate set grows geometrically while the budget does not. The ranker scores facts
by similarity to the query, and has no way to know that a fact about an intermediate
entity is the bridge the chain needs.

**This relocates the research problem** from deeper traversal to *chain-aware
ranking*.

### 4. Evidence dispersion causally drives the graph's advantage

<p align="center"><img src="figures/quality_dispersion.png" width="760" alt="Answerability against graph recall and against evidence dispersion."></p>

| Dispersion σ | BM25 | Vector | Graph | Hybrid |
|---|---|---|---|---|
| 0.0 (co-located) | 0.502 | 0.477 | 0.763 | 0.835 |
| 0.5 | 0.333 | 0.366 | 0.744 | 0.786 |
| 1.0 (scattered) | 0.291 | 0.294 | 0.714 | 0.741 |
| **Loss, 0 → 1** | **−0.211** | **−0.183** | **−0.049** | −0.094 |

Scattering evidence costs passage retrievers roughly **four times** what it costs
GraphRAG. Because σ is set by construction and everything else is held fixed, this is
a causal statement, not a correlation across corpora that differ in many ways at once.

---

## How it works

<p align="center"><img src="figures/framework.png" width="840" alt="The three-stage benchmark framework."></p>

**A. Controlled generation.** A world of entities and gold facts is rendered into a
corpus where every fact is stated in *exactly one* passage, and the fact→passage map
is recorded. The dispersion dial σ decides whether a reasoning chain's facts land in
one passage or scatter across topical clusters. Question templates deliberately use a
vocabulary disjoint from passage templates, so lexical overlap does not hand BM25 the
answer. Graphs are built at a chosen quality: oracle, rule-extracted, or damaged by
corrupting / dropping / merging a measured fraction of edges.

**B. Equal-budget retrieval.** Four retrievers — BM25, dense vectors, GraphRAG
(link → traverse → relation sweep → rank), and RRF hybrid — hand output to one packer
capped at 1,200 tokens. A unit test asserts the cap for every system on every
question; observed means span 0.7%.

**C. Measurement and decision.** Answerability is computed without a generator.
Systems are compared per condition by paired bootstrap (2,000 resamples, paired on
question identity); an interval containing zero is recorded as a **tie** rather than
resolved by the point estimate. Each condition is labelled with the *cheapest system
not significantly worse than the best*, with a usefulness floor below which the label
is `none`. A depth-4 tree is fitted to those labels and evaluated by **the value of
following it**, not by classification accuracy.

---

## Reproducing the paper

Every number in the paper and in this README comes from `results/`, which is
committed. To regenerate from scratch:

```bash
graphdecide run    --config configs/main.yaml     # ~6-8 min on an M1 Pro
graphdecide fit    --config configs/main.yaml
graphdecide report --config configs/main.yaml
python figures/make_figures.py                    # rewrites figures/*.pdf
```

`configs/quick.yaml` is a fast smoke run. `configs/neural.yaml` swaps the
dependency-free TF-IDF+SVD encoder for a sentence-transformer — use it if you have
model weights available (see [Limitations](#limitations)).

---

## Using the advisor on your own corpus

```bash
graphdecide ask --mix '{"two_hop":0.6,"single_hop":0.4}' \
                --dispersion 0.7 --graph-precision 0.8 --graph-recall 0.8
```

It returns the recommendation, the expected answerability of every system, the
context cost of each, and the caveats that apply to your situation.

Or start the web app (`graphdecide serve`) and use the **Bring your own data** tab,
which estimates dispersion and graph quality from a corpus you paste in, then returns
a recommendation together with the measured evidence behind it, the expected
answerability of every system, and the caveats that apply.

The fitted rule recovers **0.744** answerability against **0.749** for
unconditionally building the graph, while skipping graph construction in **16.7%** of
conditions.

<p align="center"><img src="figures/decision_map.png" width="840" alt="Recommendation map over question type and graph precision."></p>

**Read this honestly:** the rule does *not* beat always-building-the-graph, and
always-hybrid is the strongest fixed policy at 0.770. The rule is a structured
summary of the conditions we measured and a tool for reasoning about the trade-off —
not a validated predictor. See below.

---

## Repository layout

```
├── Demo.html              self-contained offline demo — double-click it
├── Start.command          one-click macOS launcher (venv + tests + web app)
├── src/graphdecide/
│   ├── corpus/            world building, rendering, question generation
│   ├── graphs/            extraction, controlled perturbation, graph store
│   ├── retrievers/        bm25, dense, graph, hybrid + the shared budget packer
│   ├── analysis/          bootstrap, decision tree, policy evaluation, figures
│   ├── api/               FastAPI service + web app
│   ├── advisor.py         the fitted rule, with its evidence
│   └── cli.py             generate / run / fit / report / serve / ask / export
├── tests/                 71 tests
├── configs/               quick, main, neural
├── results/               raw per-query rows, fitted rule, decision table
├── figures/               paper figures (PDF + PNG) and the script that makes them
└── docs/
```

---

## Limitations

Stated plainly, because they bound what these results mean.

1. **The corpora are synthetic.** Control over dispersion and graph quality is bought
   at the cost of the messiness of real text — ambiguous coreference, contradictory
   sources, implicit and temporally qualified facts. The effect *directions* should
   transfer, because they follow from mechanisms that do not depend on the text being
   synthetic. The *magnitudes* should not be assumed to transfer. Validation against
   real corpora is the main outstanding work.
2. **The extractor is optimistic.** The rule-based extractor reaches 0.963 precision
   on text this project's own renderer produced. Treat `extracted` as a favourable case.
3. **The shipped encoder is TF-IDF + SVD**, not a neural one, because the evaluation
   environment had no network access to model weights. A neural encoder would likely
   raise vector RAG on counting and comparison questions. It would not close the
   negation gap, which is structural rather than lexical. Use `configs/neural.yaml`.
4. **Answerability assumes a perfect reader**, so it is an upper bound on end-to-end
   accuracy. Position effects within a context window mean a real model recovers less.
5. **The corruption model preserves provenance.** Finding 2's asymmetry is a property
   of corruption that keeps its pointer; a hallucinated edge with no real passage
   behind it would not enjoy that protection.
6. **The decision rule does not generalise across graph-quality regimes.** Held out by
   regime it reaches 0.456 accuracy against a 0.532 majority baseline — worse than
   always predicting GraphRAG. Reported rather than hidden.
7. **Scale.** 200–800 passages, well below production deployments.
8. **The GraphRAG implementation is deliberately plain**, so results speak to the
   value of the graph *channel*, not to the ceiling of engineered systems.

---

## Citation

A paper describing this work is in preparation. Until it appears, please cite the
software:

```bibtex
@software{gul_graph_worth_building,
  author  = {Gul, Haji},
  title   = {When Is a Graph Worth Building? A Controlled Benchmark for
             Graph-Augmented Retrieval},
  year    = {2027},
  url     = {https://github.com/hajigul/when-is-a-graph-worth-building},
  license = {MIT}
}
```

See [`CITATION.cff`](CITATION.cff) for the machine-readable version.

## License

MIT — see [LICENSE](LICENSE).
