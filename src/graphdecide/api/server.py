"""FastAPI app: the advisor, the playground, the results explorer and uploads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from graphdecide import __version__
from graphdecide.advisor import Advisor
from graphdecide.analysis.decision import QTYPE_HOPS
from graphdecide.api.service import DISPERSION_PRESETS, GRAPH_PRESETS, get_scenario, run_playground
from graphdecide.config import CostConfig
from graphdecide.paths import rule_path

STATIC = Path(__file__).parent / "static"


class AdviseRequest(BaseModel):
    question_mix: dict[str, float] = Field(default_factory=lambda: {"single_hop": 1.0})
    corpus_size: int = 5000
    dispersion: float = 0.7
    graph_precision: float = 0.85
    graph_recall: float = 0.80
    max_hops: int = 2
    monthly_queries: int = 100_000
    usd_per_1k_context_tokens: float = 0.00015


class PlaygroundRequest(BaseModel):
    question_id: str | None = None
    question_text: str | None = None
    dispersion: str = "scattered"
    graph: str = "extracted"
    corpus_size: int = 400
    max_hops: int = 2


class UploadRequest(BaseModel):
    """Bring your own data: passages, and questions with known answers."""

    passages: list[str]
    questions: list[dict[str, Any]]
    max_hops: int = 2


def create_app(results_dir: Path = Path("results"), run_name: str = "main") -> FastAPI:
    app = FastAPI(title="graphdecide", version=__version__)
    rule_file = rule_path(results_dir, run_name)
    advisor = Advisor.load(rule_file) if rule_file.exists() else None

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "rule_loaded": advisor is not None,
            "rule_path": str(rule_file),
            "question_types": sorted(QTYPE_HOPS),
            "dispersion_presets": DISPERSION_PRESETS,
            "graph_presets": sorted(GRAPH_PRESETS),
        }

    @app.post("/api/advise")
    def advise(req: AdviseRequest) -> dict[str, Any]:
        if advisor is None:
            raise HTTPException(
                503,
                f"No fitted rule at {rule_file}. Run: graphdecide run && graphdecide fit",
            )
        cost = CostConfig(
            monthly_queries=req.monthly_queries,
            usd_per_1k_context_tokens=req.usd_per_1k_context_tokens,
        )
        try:
            return advisor.advise(
                question_mix=req.question_mix,
                corpus_size=req.corpus_size,
                dispersion=req.dispersion,
                graph_precision=req.graph_precision,
                graph_recall=req.graph_recall,
                max_hops=req.max_hops,
                cost=cost,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/questions")
    def questions(
        dispersion: str = "scattered", graph: str = "extracted", corpus_size: int = 400
    ) -> dict[str, Any]:
        scenario = get_scenario(dispersion, graph, corpus_size)
        return {
            "scenario": {
                "n_chunks": len(scenario.corpus.chunks),
                "n_facts": len(scenario.corpus.triples),
                "graph_precision": scenario.quality["precision"],
                "graph_recall": scenario.quality["recall"],
                "graph": scenario.graph_stats,
            },
            "questions": [
                {
                    "id": q.id,
                    "qtype": q.qtype,
                    "text": q.text,
                    "answers": q.answers,
                    "hops": q.hops,
                    "n_gold_chunks": len(q.gold_chunks),
                }
                for q in scenario.corpus.questions
            ],
        }

    @app.post("/api/playground")
    def playground(req: PlaygroundRequest) -> dict[str, Any]:
        scenario = get_scenario(req.dispersion, req.graph, req.corpus_size, req.max_hops)
        gold = None
        text = req.question_text
        if req.question_id:
            matches = [q for q in scenario.corpus.questions if q.id == req.question_id]
            if not matches:
                raise HTTPException(404, f"no question {req.question_id}")
            gold = matches[0]
            text = gold.text
        if not text:
            raise HTTPException(400, "give a question_id or question_text")
        payload = run_playground(text, scenario, gold, req.max_hops)
        payload["question"] = {
            "text": text,
            "qtype": gold.qtype if gold else "custom",
            "answers": gold.answers if gold else [],
            "hops": gold.hops if gold else None,
        }
        payload["scenario"] = {
            "graph_precision": scenario.quality["precision"],
            "graph_recall": scenario.quality["recall"],
            "n_chunks": len(scenario.corpus.chunks),
        }
        return payload

    @app.get("/api/results")
    def results() -> dict[str, Any]:
        from graphdecide.analysis.summary import results_payload

        try:
            return results_payload(results_dir, run_name)
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/api/upload")
    def upload(req: UploadRequest) -> dict[str, Any]:
        from graphdecide.api.byod import run_user_benchmark

        if not req.passages or not req.questions:
            raise HTTPException(400, "need at least one passage and one question")
        if len(req.passages) > 4000:
            raise HTTPException(413, "cap is 4000 passages for the in-browser run")
        try:
            return run_user_benchmark(req.passages, req.questions, req.max_hops)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(404)
    def not_found(request, exc) -> JSONResponse:  # noqa: ARG001
        return JSONResponse({"error": "not found"}, status_code=404)

    return app


app = create_app()
