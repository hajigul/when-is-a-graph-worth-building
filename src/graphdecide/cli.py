"""Command line entry point: `graphdecide <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DEFAULT = Path("results")


def _load_rows(results_dir: Path, name: str):
    import pandas as pd

    from graphdecide.paths import rows_path

    path = rows_path(results_dir, name)
    if not path.exists():
        sys.exit(f"no results at {path}; run `graphdecide run` first")
    return pd.read_json(path, lines=True)


def cmd_generate(args: argparse.Namespace) -> None:
    from graphdecide.config import WorldConfig
    from graphdecide.corpus import generate_corpus

    cfg = WorldConfig(
        seed=args.seed, corpus_size=args.corpus_size, dispersion=args.dispersion
    )
    corpus = generate_corpus(cfg, name=args.name, per_type=args.per_type)
    out = Path(args.out)
    corpus.to_json(out)
    print(
        f"{corpus.name}: {len(corpus.chunks)} chunks, {len(corpus.triples)} facts, "
        f"{len(corpus.questions)} questions -> {out}"
    )


def cmd_run(args: argparse.Namespace) -> None:
    from graphdecide.runner import GridSpec, run_grid

    spec = GridSpec.from_yaml(args.config) if args.config else GridSpec()
    if args.name:
        spec.name = args.name
    if args.reader:
        spec.reader = args.reader
    print(f"grid '{spec.name}': {spec.n_conditions()} conditions, reader={spec.reader}")
    run_grid(spec, out_dir=args.out)


def cmd_fit(args: argparse.Namespace) -> None:
    from graphdecide.analysis.decision import build_decision_table, fit_rule, save_rule

    out = Path(args.out)
    rows = _load_rows(out, args.name)
    table = build_decision_table(rows, metric=args.metric)
    rule = fit_rule(table, max_depth=args.max_depth)
    save_rule(rule, table, out / f"{args.name}_rule.json")
    table.to_csv(out / f"{args.name}_decision_table.csv", index=False)
    print(rule["rules_text"])
    base = rule["baselines"]
    print(
        f"cells={rule['n_cells']}  baselines: majority={base['majority_accuracy']:.3f}"
        f"  chance(balanced)={base['chance_balanced_accuracy']:.3f}"
    )
    for held_out, scores in rule["cv"].items():
        print(
            f"  held out {held_out:22s} accuracy={scores['accuracy']:.3f}"
            f" (+/-{scores['accuracy_std']:.3f})"
            f"  balanced={scores['balanced_accuracy']:.3f}"
            f" (+/-{scores['balanced_accuracy_std']:.3f})"
        )
    print("labels:", rule["label_distribution"])
    policies = rule.get("policy_evaluation", {}).get("policies", {})
    if policies:
        print("\npolicy value (whole graph regimes held out):")
        print(f"  {'policy':18s} {'answerability':>13s} {'needs a graph':>14s}")
        for name, row in policies.items():
            print(
                f"  {name:18s} {row['answerability']:13.4f} {row['share_needing_graph']:13.1%}"
            )


def cmd_report(args: argparse.Namespace) -> None:
    from graphdecide.analysis.report import write_report

    write_report(Path(args.out), args.name)


def cmd_export(args: argparse.Namespace) -> None:
    from graphdecide.export import export_html

    print("Building a standalone page. Pre-running questions for each scenario:")
    out = export_html(
        results_dir=Path(args.out), name=args.name, out_path=args.file,
        per_type=args.per_type, progress=print,
    )
    size = out.stat().st_size / 1e6
    print(f"\nwrote {out} ({size:.2f} MB). Double-click it, no install needed.")


def cmd_serve(args: argparse.Namespace) -> None:
    import threading
    import webbrowser

    import uvicorn

    from graphdecide.api.server import create_app

    app = create_app(results_dir=Path(args.out), run_name=args.name)
    url = f"http://{args.host}:{args.port}"
    print(f"open {url}")
    if not args.no_open:
        # A short delay so the server is accepting connections when the tab loads.
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_ask(args: argparse.Namespace) -> None:
    """Answer the decision question from the command line."""
    from graphdecide.advisor import Advisor

    advisor = Advisor.load(Path(args.out) / f"{args.name}_rule.json")
    mix = json.loads(args.mix) if args.mix else {"single_hop": 0.5, "two_hop": 0.5}
    verdict = advisor.advise(
        question_mix=mix,
        corpus_size=args.corpus_size,
        dispersion=args.dispersion,
        graph_precision=args.graph_precision,
        graph_recall=args.graph_recall,
        max_hops=args.max_hops,
    )
    print(json.dumps(verdict, indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="graphdecide",
        description="When is a knowledge graph worth it for retrieval? Measure it, then decide.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write one benchmark corpus to disk")
    g.add_argument("--out", default="data/sample_corpus.json")
    g.add_argument("--name", default="sample")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--corpus-size", type=int, default=400)
    g.add_argument("--dispersion", type=float, default=0.9)
    g.add_argument("--per-type", type=int, default=12)
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("run", help="run a condition grid")
    r.add_argument("--config", default=None, help="YAML grid spec (configs/*.yaml)")
    r.add_argument("--out", default=str(ROOT_DEFAULT))
    r.add_argument("--name", default=None)
    r.add_argument("--reader", default=None, choices=["none", "ollama"])
    r.set_defaults(func=cmd_run)

    f = sub.add_parser("fit", help="fit the decision rule from a finished run")
    f.add_argument("--out", default=str(ROOT_DEFAULT))
    f.add_argument("--name", default="main")
    f.add_argument("--metric", default="answerable")
    f.add_argument("--max-depth", type=int, default=4)
    f.set_defaults(func=cmd_fit)

    p = sub.add_parser("report", help="write figures and a markdown summary")
    p.add_argument("--out", default=str(ROOT_DEFAULT))
    p.add_argument("--name", default="main")
    p.set_defaults(func=cmd_report)

    e = sub.add_parser("export", help="write a single self-contained HTML page")
    e.add_argument("--out", default=str(ROOT_DEFAULT), help="where the results live")
    e.add_argument("--name", default="main")
    e.add_argument("--file", default="Demo.html", help="the page to write")
    e.add_argument("--per-type", type=int, default=2,
                   help="pre-run this many questions of each type, per scenario")
    e.set_defaults(func=cmd_export)

    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--out", default=str(ROOT_DEFAULT))
    s.add_argument("--name", default="main")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-open", action="store_true", help="do not open a browser window")
    s.set_defaults(func=cmd_serve)

    a = sub.add_parser("ask", help="get a recommendation without the web app")
    a.add_argument("--out", default=str(ROOT_DEFAULT))
    a.add_argument("--name", default="main")
    a.add_argument("--mix", default=None, help='JSON, e.g. {"two_hop":0.6,"single_hop":0.4}')
    a.add_argument("--corpus-size", type=int, default=5000)
    a.add_argument("--dispersion", type=float, default=0.7)
    a.add_argument("--graph-precision", type=float, default=0.85)
    a.add_argument("--graph-recall", type=float, default=0.80)
    a.add_argument("--max-hops", type=int, default=2)
    a.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
