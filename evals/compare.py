"""Compare three baselines and the Supervisor on the same single questions."""

import argparse
import hashlib
import json
import logging
import math
import os
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from devaccess.agents.evidence_agent import ROUTES
from devaccess.agents.model import DEFAULT_MAX_RPM, DEFAULT_MODEL, LiteLLMClient
from devaccess.agents.supervisor import MAX_BUDGET_USD, MAX_ITERATIONS
from devaccess.retrieval.embedder import DEFAULT_EMBED_MODEL
from evals import harness
from evals.baseline import BASELINES, RetrievalPlan, run_comparison_baseline
from evals.snapshot import add_snapshot_options, select_snapshot
from evals.system_scoring import score_system_row

logger = logging.getLogger(__name__)
METHODS = (*BASELINES, "supervisor")
RAG_METHODS = ("translation-rag", "multilingual-rag")


def _run_row(
    row: dict[str, Any],
    *,
    method: str,
    model: str | None,
    route: str,
    max_iterations: int,
    max_budget: float,
    workers: int,
    plans: dict[str, RetrievalPlan],
) -> tuple[dict[str, Any], bool]:
    client = LiteLLMClient(model)
    if method == "supervisor":
        return harness.run_one_system(row, route, max_iterations, max_budget, client=client)
    kwargs = {"get_embedder": lambda: harness._SHARED_EMBEDDER} if workers > 1 else {}
    output = run_comparison_baseline(
        method, row["question_sw"], client, max_budget, shared_plan=plans[row["id"]], **kwargs
    )
    score = score_system_row(row, output)
    return output | {"score": score}, score["correct"]


def _resume_methods(
    path: Path,
    report: dict[str, Any],
    confidence: float,
) -> dict[str, tuple[dict, list[dict]]]:
    checkpoint = path.read_bytes()
    saved = json.loads(checkpoint)
    summary = saved["summary"]
    if saved["label"] != "comparison" or "snapshot_mode" in summary or "snapshot" in summary:
        raise ValueError("resume requires a live comparison checkpoint")
    for key in ("split", "n_per_method", "row_ids", "dataset_sha256", "configuration"):
        if summary[key] != report[key]:
            raise ValueError(f"comparison checkpoint has a different {key}")

    methods = {}
    for method, method_summary in summary["methods"].items():
        records = [record for record in saved["records"] if record["method"] == method]
        if (
            method not in METHODS
            or not method_summary["execution"]["complete"]
            or method_summary["n"] != report["n_per_method"]
            or method_summary["confidence"] != confidence
            or [record["id"] for record in records] != report["row_ids"]
        ):
            raise ValueError(f"invalid or incompatible checkpoint for {method}")
        methods[method] = method_summary, records

    # Run the RAG pair together so both use the same in-memory retrieval plan.
    if not all(method in methods for method in RAG_METHODS):
        for method in RAG_METHODS:
            methods.pop(method, None)
    report["resumed"] = {
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "methods": [method for method in METHODS if method in methods],
    }
    return methods


def _compare(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    out_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_records = []
    summaries: dict[str, dict] = {}
    report = {
        "split": args.split,
        "n_per_method": len(rows),
        "row_ids": [row["id"] for row in rows],
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "configuration": {
            "model": args.model,
            "supervisor_route": args.route,
            "max_iterations": args.max_iterations,
            "max_budget_usd": args.max_budget,
            "workers": args.workers,
            "model_max_rpm": int(os.getenv("DEVACCESS_MAX_RPM", DEFAULT_MAX_RPM)),
            "embedding_model": os.getenv("DEVACCESS_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            "embedding_revision": os.getenv("DEVACCESS_EMBED_REVISION"),
            "embedding_cache_size": harness.EMBED_CACHE_SIZE if args.workers > 1 else 0,
        },
        "methods": summaries,
        "complete": False,
    }
    if args.record_snapshot or args.replay_snapshot:
        report["snapshot_mode"] = "record" if args.record_snapshot else "replay"
    resumed = _resume_methods(args.resume, report, args.confidence) if args.resume else {}
    plans = {row["id"]: RetrievalPlan() for row in rows}
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault("+".join(sorted(row["evidence_needed"])), []).append(index)
    for method in METHODS:
        if method in resumed:
            summaries[method], records = resumed[method]
            all_records.extend(records)
            logger.info("Reused %d saved records for %s", len(records), method)
            continue
        runner = partial(
            _run_row,
            method=method,
            model=args.model,
            route=args.route,
            max_iterations=args.max_iterations,
            max_budget=args.max_budget,
            workers=args.workers,
            plans=plans,
        )
        summary, records = harness.evaluate(
            rows,
            runner,
            method,
            args.confidence,
            workers=args.workers,
        )
        summary["by_evidence"] = {
            group: harness._summarize([records[i] for i in indices], args.confidence)
            for group, indices in sorted(groups.items())
        }
        summaries[method] = summary
        all_records.extend(record | {"method": method} for record in records)
        harness._write_results(report, all_records, "comparison", out_path)
    return report, all_records


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=harness.DATASET_PATH)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--model", help="Shared answer model (defaults to DEVACCESS_MODEL)")
    parser.add_argument("--route", choices=ROUTES, default="translated", help="Supervisor route")
    parser.add_argument("--limit", type=int, help="Only run this many single questions")
    parser.add_argument("--ids", nargs="+", help="Only run these single-question IDs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--max-budget", type=float, default=MAX_BUDGET_USD)
    parser.add_argument(
        "--confidence",
        type=float,
        choices=sorted(harness.Z_SCORES),
        default=harness.DEFAULT_CONFIDENCE,
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path, help="Reuse completed methods from a live run")
    add_snapshot_options(parser)
    return parser


def main() -> None:
    """Run the four methods, save matched records and report snapshot coverage."""
    parser = _arguments()
    args = parser.parse_args()
    snapshot = select_snapshot(parser, args)
    load_dotenv(find_dotenv(usecwd=True))
    args.model = args.model or os.getenv("DEVACCESS_MODEL", DEFAULT_MODEL)
    if args.resume and snapshot:
        parser.error("resume is available for live validation comparisons only")
    if args.workers < 1 or args.max_iterations < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, iterations and limit must be positive")
    if not math.isfinite(args.max_budget) or args.max_budget <= 0:
        parser.error("max budget must be finite and positive")
    if args.out and args.out.resolve() == args.dataset.resolve():
        parser.error("write comparison results to a different file from the dataset")
    rows = [
        row
        for row in harness.load_dataset(args.dataset, split=args.split)
        if row["type"] == "single"
    ]
    if args.ids:
        if missing := set(args.ids) - {row["id"] for row in rows}:
            parser.error(f"single-question IDs unavailable in {args.split}: {sorted(missing)}")
        rows = [row for row in rows if row["id"] in args.ids]
    rows = rows[: args.limit]
    if not rows:
        parser.error("no single questions to compare")
    if args.workers > 1:
        harness._configure_concurrency()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out or harness.RESULTS_DIR / f"comparison-{stamp}.json"
    try:
        with snapshot.activate() if snapshot else nullcontext():
            summary, records = _compare(rows, args, out_path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if args.resume:
            parser.error(str(exc))
        raise
    if snapshot:
        summary["snapshot"] = snapshot.finish()
    summary["complete"] = not snapshot or summary["snapshot"]["complete"]
    path = harness._write_results(summary, records, "comparison", out_path)
    logger.info("Saved %d matched records to %s", len(records), path)
    if snapshot and not summary["snapshot"]["complete"]:
        raise SystemExit("source snapshot incomplete; see the saved run report")


if __name__ == "__main__":
    main()
