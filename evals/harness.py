"""Run the eval set against your system and report scores with confidence intervals.

Run it:
    uv run python -m evals.harness
    uv run python -m evals.harness --limit 20 --out evals/results/run.json

This file is a skeleton. Two functions are yours to fill in: `load_dataset` and
`run_one`. Everything else, including the statistics and the results file, works
as given.

Why the confidence interval is not optional: a rate without n beside it cannot be
compared to anything. Twenty questions cannot separate 80 percent from 60 percent,
and a reviewer who sees a bare percentage assumes the worst.
"""

import argparse
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from contextvars import copy_context
from datetime import UTC, datetime
from functools import partial, wraps
from pathlib import Path
from typing import Any

from devaccess.agents.contracts import ConversationState, SupervisorResult
from devaccess.agents.data_agent import run_data_agent
from devaccess.agents.evidence_agent import (
    MAX_BUDGET_USD,
    MAX_ITERATIONS,
    ROUTES,
    run_evidence_agent,
)
from devaccess.agents.model import ModelClient
from devaccess.agents.supervisor import MAX_ITERATIONS as SUPERVISOR_MAX_ITERATIONS
from devaccess.agents.supervisor import run_supervisor
from devaccess.retrieval.embedder import get_default_embedder
from devaccess.retrieval.passage_cache import configured_passage_cache
from devaccess.tools import data, documents, iati
from devaccess.turn_runtime import measure, turn_lock
from evals.data_scoring import score_data_row
from evals.evidence_scoring import score_evidence_row
from evals.schema import validate_row
from evals.snapshot import add_snapshot_options, select_snapshot
from evals.system_scoring import score_system_row

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

DATASET_PATH: Path = Path("evals/dataset/eval_set.jsonl")
RESULTS_DIR: Path = Path("evals/results")
DEFAULT_CONFIDENCE: float = 0.95

# z for a two-sided normal interval, by confidence level
Z_SCORES: dict[float, float] = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}
_CACHE_LOCK = threading.RLock()
_EMBED_LOCK = threading.Lock()
EMBED_CACHE_SIZE = 2048


class _SharedEmbedder:
    """Serialize encoding and reuse recent vectors within the run."""

    def __init__(self) -> None:
        self._vectors: OrderedDict[str, list[float]] = OrderedDict()

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        with turn_lock(_EMBED_LOCK, "embedding_wait_s"):
            missing = list(dict.fromkeys(text for text in texts if text not in self._vectors))
            if missing:
                with measure("embedding_encode_s"):
                    vectors = get_default_embedder().encode(missing)
                self._vectors.update(zip(missing, vectors, strict=True))
            for text in texts:
                self._vectors.move_to_end(text)
            result = [self._vectors[text] for text in texts]
            while len(self._vectors) > EMBED_CACHE_SIZE:
                self._vectors.popitem(last=False)
            return result


_SHARED_EMBEDDER = _SharedEmbedder()


def _locked_fetch(
    function: Callable[..., Any],
) -> Callable[..., Any]:
    @wraps(function)
    def call(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        with turn_lock(_CACHE_LOCK, "source_wait_s"):
            return function(*args, **kwargs)

    return call


def _configure_concurrency() -> None:
    global run_supervisor
    # Existing worker caches are not atomic; serialize their access in this process.
    for module, name in (
        (data, "_fetch_json"),
        (documents, "_fetch_json"),
        (documents, "_fetch_text"),
        (iati, "_fetch_iati"),
    ):
        setattr(module, name, _locked_fetch(getattr(module, name)))
    evidence_runner = partial(
        run_evidence_agent, embedder=_SHARED_EMBEDDER, passage_cache=configured_passage_cache()
    )
    run_supervisor = partial(run_supervisor, evidence_runner=evidence_runner)


def _evaluate_row(
    row: dict[str, Any],
    runner: Callable[[dict], tuple[Any, bool]],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        output, correct = runner(row)
        error = None
    except Exception as exc:
        logger.exception("evaluation row %s failed", row.get("id"))
        output, correct, error = None, False, str(exc)
    return {
        "id": row.get("id"),
        "input": row.get("input") or row.get("question_sw"),
        "expected": row.get("expected") or row.get("expected_data") or row.get("expected_sources"),
        "output": output,
        "correct": bool(correct),
        "error": error,
        "latency_s": time.perf_counter() - started,
    }


def _iter_records(
    rows: list[dict],
    runner: Callable[[dict], tuple[Any, bool]],
    workers: int,
) -> Iterator[tuple[int, dict[str, Any]]]:
    if workers == 1:
        for index, row in enumerate(rows):
            yield index, _evaluate_row(row, runner)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(copy_context().run, _evaluate_row, row, runner): i
            for i, row in enumerate(rows)
        }
        for future in as_completed(futures):
            yield futures[future], future.result()


def _evaluation_summary(
    records: list[dict],
    confidence: float,
    workers: int,
    started: float,
    complete: bool,
) -> dict[str, Any]:
    summary = _summarize(records, confidence)
    summary["detail"] = _detail(records)
    summary.update(_turn_summary(records, confidence))
    summary["execution"] = {
        "complete": complete,
        "concurrency": workers,
        "elapsed_s": time.perf_counter() - started,
    }
    return summary


def _run_system_turn(
    turn: dict[str, Any],
    context: ConversationState,
    route: str,
    max_iterations: int,
    max_budget_usd: float,
    client: ModelClient | None,
) -> tuple[dict[str, Any], ConversationState]:
    started = time.perf_counter()
    try:
        result = run_supervisor(
            turn["question_sw"],
            state=context,
            route=route,
            max_iterations=max_iterations,
            max_budget_usd=max_budget_usd,
            **({"client": client} if client is not None else {}),
        )
    except Exception as exc:
        result = SupervisorResult(
            state=context,
            stop_reason="error",
            errors=[type(exc).__name__],
            latency_s=time.perf_counter() - started,
        )
    output = result.to_dict()
    score = score_system_row(turn, output)
    record = {
        "question_sw": turn["question_sw"],
        "output": output,
        "score": score,
        "correct": score["correct"],
        "latency_s": result.latency_s,
    }
    return record, result.state or context


def _conversation_output(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    keys = {key for r in records for key in r["score"]}
    score = {
        key: all(r["score"][key] for r in records if r["score"].get(key) is not None)
        for key in keys
        if any(isinstance(r["score"].get(key), bool) for r in records)
    }
    correct = bool(records) and all(r["correct"] for r in records)
    return {
        "turns": records,
        "score": score | {"correct": correct},
        "stop_reason": "reported" if correct else "conversation_failed",
        "errors": [error for r in records for error in r["output"].get("errors", [])],
        **{
            key: sum(r["output"][key] for r in records)
            for key in ("steps", "cost_usd", "prompt_tokens", "completion_tokens")
        },
    }, correct


def _turn_summary(
    records: list[dict[str, Any]],
    confidence: float,
) -> dict[str, Any]:
    turn_records = [
        {
            "correct": turn["correct"],
            "latency_s": turn["latency_s"],
            "output": turn["output"] | {"score": turn["score"]},
            "error": None,
        }
        for record in records
        if record["output"]
        for turn in record["output"].get("turns", [])
    ]
    if not turn_records:
        return {}
    summary = _summarize(turn_records, confidence)
    summary["detail"] = _detail(turn_records)
    return {"conversation_turns": summary}


def _wilson_interval(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves at small n, which is exactly where class projects live.

    Args:
        successes: Number of successes.
        n: Number of trials.
        confidence: Confidence level. One of the keys of Z_SCORES.

    Returns:
        The (low, high) bounds as proportions. Returns (0.0, 0.0) when n is 0.

    Example:
        >>> low, high = _wilson_interval(137, 200)
        >>> round(low, 3), round(high, 3)
        (0.618, 0.745)
    """
    if n == 0:
        return (0.0, 0.0)

    z = Z_SCORES.get(confidence, Z_SCORES[DEFAULT_CONFIDENCE])
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _summarize(
    records: list[dict],
    confidence: float,
) -> dict:
    """Aggregate per-example records into the numbers you put in the paper.

    Args:
        records: One dict per example, each with a boolean "correct" key and a
            float "latency_s" key.
        confidence: Confidence level for the interval.

    Returns:
        A summary dict with n, the score, the interval, and latency percentiles.
    """
    n = len(records)
    successes = sum(1 for r in records if r.get("correct"))
    low, high = _wilson_interval(successes, n, confidence)

    latencies = sorted(r.get("latency_s", 0.0) for r in records)

    def pct(q: float) -> float:
        if not latencies:
            return 0.0
        return latencies[min(len(latencies) - 1, int(q * len(latencies)))]

    return {
        "n": n,
        "successes": successes,
        "score": successes / n if n else 0.0,
        "confidence": confidence,
        "ci_low": low,
        "ci_high": high,
        "latency_p50_s": pct(0.50),
        "latency_p95_s": pct(0.95),
    }


def _write_results(
    summary: dict,
    records: list[dict],
    label: str,
    out_path: Path | None,
) -> Path:
    """Write a timestamped results file and return where it went.

    Args:
        summary: Output of _summarize.
        records: Per-example records.
        label: What produced these numbers, for example "system" or "baseline".
        out_path: Explicit destination, or None to auto-name inside RESULTS_DIR.

    Returns:
        The path written.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_path or RESULTS_DIR / f"{label}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "label": label,
        "timestamp_utc": stamp,
        "summary": summary,
        "records": records,
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)
    return path


def _report(
    summary: dict,
    label: str,
) -> None:
    """Print the summary in the shape the paper needs.

    Args:
        summary: Output of _summarize.
        label: What produced these numbers.
    """
    print(f"\n{label}")
    print(f"  score      : {summary['score']:.3f} (n={summary['n']})")
    print(
        f"  {int(summary['confidence'] * 100)}% CI    : "
        f"{summary['ci_low']:.3f} to {summary['ci_high']:.3f}"
    )
    print(
        f"  latency    : p50 {summary['latency_p50_s']:.2f}s, p95 {summary['latency_p95_s']:.2f}s"
    )
    detail = summary.get("detail") or {}
    for key in ("indicator_ok", "value_ok", "gap_ok"):
        rate = detail.get(key)
        if rate:
            print(
                f"  {key:<13}: {rate['rate']:.3f} (n={rate['n']}, "
                f"CI {rate['ci_low']:.3f} to {rate['ci_high']:.3f})"
            )
    if detail:
        print(
            f"  mean steps : {detail['mean_steps']:.1f}, mean cost ${detail['mean_cost_usd']:.4f}, "
            f"total ${detail['total_cost_usd']:.3f}, stops {detail['stop_reasons']}, "
            f"errors {detail['errors']}"
        )
    print(
        f"\n  for the paper: {summary['score'] * 100:.1f}% "
        f"(n={summary['n']}, {int(summary['confidence'] * 100)}% CI "
        f"{summary['ci_low'] * 100:.1f}-{summary['ci_high'] * 100:.1f})"
    )


def load_dataset(
    path: Path = DATASET_PATH,
    limit: int | None = None,
    split: str | None = None,
) -> list[dict]:
    """Load the eval set, check every row against evals/schema.py, and filter.

    Rows are single questions or conversations; the fields are documented in
    evals/dataset/README.md. Use split="validation" while tuning. The "test"
    split is for the single final run against the frozen snapshot.

    Args:
        path: Path to the JSONL eval set.
        limit: Stop after this many rows, for a fast loop while developing.
        split: Keep only rows in this split ("validation" or "test"), or all if None.

    Returns:
        The rows, in file order.

    Raises:
        FileNotFoundError: If the eval set does not exist yet.
        ValueError: If any row fails schema validation.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No eval set at {path}. Create it before you build the system, not after. "
            f"See EVALUATION.md."
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            problems = validate_row(row)
            if problems:
                raise ValueError("; ".join(problems))
            if split and row["split"] != split:
                continue
            rows.append(row)
            if limit and len(rows) >= limit:
                break

    logger.info(f"loaded {len(rows)} eval examples from {path}")
    return rows


SUPPORTED_EVIDENCE: frozenset[str] = frozenset({"data"})
AGENTS: tuple[str, ...] = ("data", "evidence", "supervisor")


def supported_rows(
    rows: list[dict],
    agent: str = "data",
) -> list[dict]:
    """Keep the rows an agent can answer on its own.

    data: single questions that need data only. evidence: single questions that need
    documents, alone or with data; only their document part is scored. Conversations
    need the Supervisor and are left out of both. The baseline uses the data filter.

    Args:
        rows: Rows from load_dataset.
        agent: "data" or "evidence".

    Returns:
        The supported rows, in order.
    """
    if agent == "supervisor":
        return rows
    if agent == "evidence":
        kept = [
            row for row in rows if row["type"] == "single" and "documents" in row["evidence_needed"]
        ]
    else:
        kept = [
            row
            for row in rows
            if row["type"] == "single" and set(row["evidence_needed"]) <= SUPPORTED_EVIDENCE
        ]
    logger.info(f"{len(kept)} of {len(rows)} rows are supported by the {agent} agent")
    return kept


def run_one(
    row: dict,
) -> tuple[Any, bool]:
    """Run the Data Agent on one row and score it against the row's expected data.

    Args:
        row: One row from load_dataset.

    Returns:
        A tuple of (output, correct). Output holds the agent's structured result and
        the per-check score.
    """
    result = run_data_agent(row["question_sw"])
    score = score_data_row(row, result.values, result.data_missing)
    return {**result.to_dict(), "score": score}, score["correct"]


def run_one_evidence(
    row: dict,
    route: str = "translated",
    oracle_english: bool = False,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> tuple[Any, bool]:
    """Run the Evidence Agent on one row and score it against the expected documents.

    Args:
        row: One row from load_dataset.
        route: "translated" or "swahili", passed to the agent.
        oracle_english: Give the agent the hand-written question_en as its English
            request. Diagnostic only: it shows the cost of translation errors, and its
            numbers are never the system's headline result.
        max_iterations: Hard ceiling on the agent's model calls.
        max_budget_usd: Stop the agent once estimated spend reaches this.

    Returns:
        A tuple of (output, correct).
    """
    request_en = row["question_en"] if oracle_english else None
    result = run_evidence_agent(
        row["question_sw"],
        request_en=request_en,
        route=route,
        max_iterations=max_iterations,
        max_budget_usd=max_budget_usd,
    )
    score = score_evidence_row(row, result.sources, result.passages)
    expected = [s["id"] for s in row["expected_sources"]]
    return {**result.to_dict(), "expected_sources": expected, "score": score}, score["correct"]


def _select_runner(
    agent: str,
    route: str,
    oracle_english: bool,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> tuple[Callable[[dict], tuple[Any, bool]], str]:
    """Return the runner and the results label for a configuration."""
    if agent == "data":
        return run_one, "system"
    if agent == "supervisor":
        if oracle_english:
            raise ValueError("Supervisor evaluation must not use reference English requests")
        return partial(
            run_one_system,
            route=route,
            max_iterations=max_iterations,
            max_budget_usd=max_budget_usd,
        ), f"supervisor-{route}"
    label = f"evidence-{route}" + ("-oracle" if oracle_english else "")
    runner = partial(
        run_one_evidence,
        route=route,
        oracle_english=oracle_english,
        max_iterations=max_iterations,
        max_budget_usd=max_budget_usd,
    )
    return runner, label


def run_one_system(
    row: dict[str, Any],
    route: str = "translated",
    max_iterations: int = SUPERVISOR_MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    client: ModelClient | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run one single question or an ordered conversation without reference leakage.

    Only question_sw and prior application state enter the system. Each conversation
    starts empty. Overall conversation correctness requires every turn to pass.
    """
    context = ConversationState(str(row["id"]))
    turns = row["turns"] if row["type"] == "conversation" else [row]
    records = []
    for index, turn in enumerate(turns, start=1):
        record, context = _run_system_turn(
            turn, context, route, max_iterations, max_budget_usd, client
        )
        records.append(record | {"id": f"{row['id']}:{index}"})
    if row["type"] == "single":
        output = records[0]["output"] | {"score": records[0]["score"]}
        return output, output["score"]["correct"]
    return _conversation_output(records)


def _rate(
    records: list[dict],
    key: str,
) -> dict | None:
    """Rate of a boolean score key over the records that have it (None entries skipped)."""
    flags = [
        r["output"]["score"][key]
        for r in records
        if r["output"] and r["output"]["score"].get(key) is not None
    ]
    if not flags:
        return None
    low, high = _wilson_interval(sum(flags), len(flags))
    return {"n": len(flags), "rate": sum(flags) / len(flags), "ci_low": low, "ci_high": high}


def _mean_score(
    records: list[dict],
    key: str,
) -> float | None:
    """Mean of a numeric score key over the records that have it."""
    values = [
        r["output"]["score"][key]
        for r in records
        if r["output"] and r["output"]["score"].get(key) is not None
    ]
    return sum(values) / len(values) if values else None


def _detail(
    records: list[dict],
) -> dict:
    """Break the run down: sub-metrics, cost, steps and why runs stopped."""
    outputs = [r["output"] for r in records if r["output"]]
    count = len(outputs) or 1
    stops: dict[str, int] = {}
    for out in outputs:
        stops[out["stop_reason"]] = stops.get(out["stop_reason"], 0) + 1
    return {
        "indicator_ok": _rate(records, "indicator_ok"),
        "value_ok": _rate(records, "value_ok"),
        "gap_ok": _rate(records, "gap_ok"),
        "source_ok": _rate(records, "source_ok"),
        "rating_ok": _rate(records, "rating_ok"),
        "context_ok": _rate(records, "context_ok"),
        "mean_source_precision": _mean_score(records, "source_precision"),
        "mean_lesson_coverage": _mean_score(records, "lesson_coverage"),
        "mean_steps": sum(o["steps"] for o in outputs) / count,
        "mean_cost_usd": sum(o["cost_usd"] for o in outputs) / count,
        "total_cost_usd": sum(o["cost_usd"] for o in outputs),
        "stop_reasons": stops,
        "errors": sum(1 for r in records if r["error"] or (r["output"] or {}).get("errors")),
    }


def evaluate(
    rows: list[dict],
    runner: Callable[[dict], tuple[Any, bool]] = run_one,
    label: str = "system",
    confidence: float = DEFAULT_CONFIDENCE,
    workers: int = 1,
    checkpoint_path: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Run every example through a runner and collect per-example records.

    Shared by the harness and the baseline, so both are scored identically. That
    is the point of a baseline: same set, same scorer, different system.

    Args:
        rows: Eval examples.
        runner: Callable taking a row and returning (output, correct).
        label: What is being evaluated, for logging.
        confidence: Confidence level for the interval.
        workers: Independent rows in flight; turns within a row stay sequential.
        checkpoint_path: Optional incremental result file, marked incomplete until done.

    Returns:
        A tuple of (summary, records).
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    started = time.perf_counter()
    records: dict[int, dict[str, Any]] = {}
    for index, record in _iter_records(rows, runner, workers):
        records[index] = record
        ordered = [records[i] for i in sorted(records)]
        if checkpoint_path is not None:
            summary = _evaluation_summary(ordered, confidence, workers, started, False)
            _write_results(summary, ordered, label, checkpoint_path)
        logger.info(
            "%s %s/%s: %s correct=%s",
            label,
            len(records),
            len(rows),
            record["id"],
            record["correct"],
        )
    ordered = [records[i] for i in sorted(records)]
    summary = _evaluation_summary(ordered, confidence, workers, started, True)
    if checkpoint_path is not None:
        _write_results(summary, ordered, label, checkpoint_path)
    return summary, ordered


def main() -> None:
    """Parse arguments, run the eval set, report and save."""
    parser = argparse.ArgumentParser(
        description="Run the eval set against your system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    # the whole set
    uv run python -m evals.harness

    # a fast loop while developing
    uv run python -m evals.harness --limit 20

    # the Evidence Agent on the validation split
    uv run python -m evals.harness --agent evidence --split validation

    # the baseline, for comparison
    uv run python -m evals.baseline
""",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help=f"Path to the eval set (default: {DATASET_PATH})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only run this many examples",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Run these row IDs only, after applying the split and agent filters",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Supervisor only: independent rows in flight (default: 1)",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        help="Only run this split. Run test once, after the configuration is frozen",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        choices=sorted(Z_SCORES),
        help=f"Confidence level (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--agent",
        choices=AGENTS,
        default="data",
        help="Which agent to evaluate (default: data)",
    )
    parser.add_argument(
        "--route",
        choices=ROUTES,
        default="translated",
        help="Evidence Agent ranking route (default: translated)",
    )
    parser.add_argument(
        "--oracle-english",
        action="store_true",
        help="Evidence Agent only: give it question_en. Diagnostic, not a headline number",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Model calls per turn: Evidence defaults to 8; Supervisor to 16, shared",
    )
    parser.add_argument(
        "--max-budget",
        type=float,
        default=MAX_BUDGET_USD,
        help="Evidence/Supervisor: estimated spend ceiling per turn (USD)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write results here instead of an auto-named file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    add_snapshot_options(parser)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("workers must be positive")
    if args.agent == "supervisor" and args.split is None:
        parser.error("choose --split validation; reserve test for the configuration freeze")
    snapshot = None
    if args.agent == "supervisor" or args.record_snapshot or args.replay_snapshot:
        if args.split is None:
            parser.error("choose an explicit --split when using a snapshot")
        snapshot = select_snapshot(parser, args)
    if args.workers > 1:
        if args.agent != "supervisor":
            parser.error("concurrent execution is supported for Supervisor only")
        _configure_concurrency()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    rows = supported_rows(load_dataset(args.dataset, split=args.split), args.agent)
    if args.ids:
        missing = set(args.ids) - {row["id"] for row in rows}
        if missing:
            parser.error(f"IDs not available after filters: {sorted(missing)}")
        rows = [row for row in rows if row["id"] in args.ids]
    rows = rows[: args.limit] if args.limit else rows
    default_steps = SUPERVISOR_MAX_ITERATIONS if args.agent == "supervisor" else MAX_ITERATIONS
    iterations = args.max_iterations if args.max_iterations is not None else default_steps
    runner, label = _select_runner(
        args.agent, args.route, args.oracle_english, iterations, args.max_budget
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out or RESULTS_DIR / f"{label}-{stamp}.json"
    with snapshot.activate() if snapshot else nullcontext():
        summary, records = evaluate(
            rows, runner, label, args.confidence, workers=args.workers, checkpoint_path=out_path
        )
    summary["execution"]["split"] = args.split
    if snapshot:
        summary["snapshot"] = snapshot.finish()
    _report(summary, label)
    path = _write_results(summary, records, label, out_path)
    logger.info(f"wrote {path}")
    if snapshot and not summary["snapshot"]["complete"]:
        raise SystemExit("source snapshot incomplete; see the saved run report")


if __name__ == "__main__":
    main()
