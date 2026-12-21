"""Measure end-to-end Supervisor turns at a fixed concurrency."""

from __future__ import annotations

import argparse
import logging
import math
import os
import platform
import time
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

from benchmarks.traces import TracedModelClient, load_tracer, verify_traces
from devaccess.agents.evidence_agent import ROUTES, run_evidence_agent
from devaccess.agents.model import LiteLLMClient
from devaccess.agents.supervisor import MAX_BUDGET_USD, MAX_ITERATIONS
from devaccess.retrieval.embedder import DEFAULT_EMBED_MODEL
from devaccess.retrieval.passage_cache import configured_passage_cache
from devaccess.turn_runtime import track_timings
from evals import harness
from evals.snapshot import add_snapshot_options, select_snapshot

if TYPE_CHECKING:
    from langfuse import Langfuse

logger = logging.getLogger(__name__)


@dataclass
class _MeasuredEmbedder:
    calls: int = 0
    texts: int = 0

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        self.calls += 1
        self.texts += len(texts)
        return harness._SHARED_EMBEDDER.encode(texts)


def _measure_turn(
    row: dict[str, Any],
    *,
    model: str | None,
    route: str,
    max_iterations: int,
    max_budget: float,
    tracer: Langfuse | None = None,
    turn_timeout: float | None = None,
) -> tuple[dict[str, Any], bool]:
    if tracer is None:
        client = LiteLLMClient(model, max_rpm=0, sdk_retries=0)
        observation = nullcontext()
    else:
        client = TracedModelClient(model, tracer)
        observation = tracer.start_as_current_observation(
            as_type="span",
            name="benchmark-turn",
            metadata={"question_id": row["id"]},
        )
    embedder = _MeasuredEmbedder()
    evidence_runner = partial(
        run_evidence_agent, embedder=embedder, passage_cache=configured_passage_cache()
    )
    with observation, track_timings() as timings:
        trace_id = tracer.get_current_trace_id() if tracer else None
        result = harness.run_supervisor(
            row["question_sw"],
            client=client,
            route=route,
            max_iterations=max_iterations,
            max_budget_usd=max_budget,
            evidence_runner=evidence_runner,
            max_seconds=turn_timeout,
        )
    return {
        "stop_reason": result.stop_reason,
        "errors": result.errors,
        "steps": result.steps,
        "provider_attempts": client.provider_attempts,
        "rate_limit_retries": client.rate_limit_retries,
        "unpriced_provider_attempts": client.provider_attempts - client.usage_reports,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "estimated_cost_usd": result.cost_usd,
        "model_latency_s": result.model_latency_s,
        "embedding_calls": embedder.calls,
        "embedded_texts": embedder.texts,
        "timings_s": timings,
        "configuration": result.configuration,
        "langfuse_trace_id": trace_id,
    }, result.stop_reason == "reported" and bool(result.answer_sw.strip())


def _summary(
    records: list[dict[str, Any]],
    elapsed: float,
    concurrency: int,
) -> dict[str, Any]:
    outputs = [record["output"] for record in records if record["output"] is not None]
    latencies = sorted(record["latency_s"] for record in records)
    n = len(records)
    costs = sum(output["estimated_cost_usd"] for output in outputs)
    return {
        "unit": "one user question turn",
        "concurrency": concurrency,
        "n": n,
        "reported_answers": sum(record["answer_reported"] for record in records),
        "errors": sum(
            bool(record["error"])
            or (record["output"] is not None and bool(record["output"]["errors"]))
            for record in records
        ),
        "stop_reasons": dict(Counter(output["stop_reason"] for output in outputs)),
        "latency_p50_s": median(latencies),
        "latency_p95_s": latencies[math.ceil(0.95 * n) - 1],
        "elapsed_s": elapsed,
        "turns_per_min": 60 * n / elapsed,
        "estimated_cost_usd": costs,
        "estimated_cost_per_turn_usd": costs / n,
        "turns_without_accounting": n - len(outputs),
        **{
            key: sum(output[key] for output in outputs)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "steps",
                "provider_attempts",
                "rate_limit_retries",
                "unpriced_provider_attempts",
                "embedding_calls",
                "embedded_texts",
            )
        },
    }


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=harness.DATASET_PATH)
    parser.add_argument("--model", help="Answer model (defaults to DEVACCESS_MODEL)")
    parser.add_argument("--route", choices=ROUTES, default="translated")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Run this many validation single questions")
    parser.add_argument("--ids", nargs="+", help="Run these validation single-question IDs")
    parser.add_argument("--warmup", type=int, default=0, help="Turns to run outside measurement")
    parser.add_argument(
        "--cache-state",
        choices=("cold", "warm", "mixed", "unknown"),
        default="unknown",
        help="Describe the cache state at measurement start",
    )
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--max-budget", type=float, default=MAX_BUDGET_USD)
    parser.add_argument("--turn-timeout", type=float, help="Optional turn time budget in seconds")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--langfuse", action="store_true", help="Record and verify cost traces")
    add_snapshot_options(parser)
    return parser


def run_benchmark(
    rows: list[dict[str, Any]],
    runner: Callable[[dict], tuple[dict, bool]],
    concurrency: int,
) -> tuple[dict, list[dict]]:
    """Time submitted turns and keep the raw records in workload order."""
    if not rows or concurrency < 1:
        raise ValueError("benchmark needs at least one turn and positive concurrency")
    questions = [{"id": row["id"], "question_sw": row["question_sw"]} for row in rows]
    started = time.perf_counter()
    indexed = list(harness._iter_records(questions, runner, concurrency))
    elapsed = time.perf_counter() - started
    records = []
    for _, record in sorted(indexed):
        record["answer_reported"] = record.pop("correct")
        record.pop("expected")
        records.append(record)
    return _summary(records, elapsed, concurrency), records


def main() -> None:
    """Run the validation workload and save the measured JSON."""
    parser = _arguments()
    args = parser.parse_args()
    snapshot = select_snapshot(parser, args)
    if min(args.concurrency, args.max_iterations) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("concurrency, iterations and limit must be positive")
    if not math.isfinite(args.max_budget) or args.max_budget <= 0:
        parser.error("max budget must be finite and positive")
    if args.turn_timeout is not None and (
        not math.isfinite(args.turn_timeout) or args.turn_timeout <= 0
    ):
        parser.error("turn timeout must be finite and positive")
    if args.out and args.out.resolve() == args.dataset.resolve():
        parser.error("write benchmark results to a different file from the dataset")
    rows = [
        row
        for row in harness.load_dataset(args.dataset, split="validation")
        if row["type"] == "single"
    ]
    if args.ids:
        if missing := set(args.ids) - {row["id"] for row in rows}:
            parser.error(f"validation single-question IDs unavailable: {sorted(missing)}")
        rows = [row for row in rows if row["id"] in args.ids]
    rows = rows[: args.limit]
    if not rows or not 0 <= args.warmup <= len(rows):
        parser.error("choose a nonempty workload and a warmup count within its size")
    if args.concurrency > 1:
        harness._configure_concurrency()
    try:
        tracer = load_tracer() if args.langfuse else None
    except ValueError as exc:
        parser.error(str(exc))
    runner = partial(
        _measure_turn,
        model=args.model,
        route=args.route,
        max_iterations=args.max_iterations,
        max_budget=args.max_budget,
        tracer=tracer,
        turn_timeout=args.turn_timeout,
    )
    with snapshot.activate() if snapshot else nullcontext():
        if args.warmup:
            warmup_summary, _ = run_benchmark(
                rows[: args.warmup], partial(runner, tracer=None), args.concurrency
            )
        summary, records = run_benchmark(rows, runner, args.concurrency)
    summary["workload"] = {
        "dataset": str(args.dataset),
        "split": "validation",
        "warmup": args.warmup,
    }
    if args.warmup:
        summary["warmup_summary"] = warmup_summary
    summary["environment"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cache_state": args.cache_state,
        "max_rpm": 0,
        "sdk_retries": 0,
        "embedding_model": os.getenv("DEVACCESS_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "embedding_revision": os.getenv("DEVACCESS_EMBED_REVISION"),
        "embedding_device": os.getenv("DEVACCESS_EMBED_DEVICE"),
        "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
        "embedding_cache_size": harness.EMBED_CACHE_SIZE,
        "precomputed_passages": configured_passage_cache() is not None,
        "turn_timeout_s": args.turn_timeout,
    }
    if snapshot:
        summary["snapshot"] = snapshot.finish()
    if tracer is not None:
        summary["langfuse"] = verify_traces(tracer, records)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(f"benchmarks/results/benchmark-{stamp}.json")
    path = harness._write_results(summary, records, "benchmark", out)
    logger.info("Saved %d measured turns to %s", summary["n"], path)
    if snapshot and not summary["snapshot"]["complete"]:
        raise SystemExit("source snapshot incomplete; see the saved run report")
    if tracer is not None and not summary["langfuse"]["verified"]:
        raise SystemExit("Langfuse trace totals did not reconcile; see the saved run report")


if __name__ == "__main__":
    main()
