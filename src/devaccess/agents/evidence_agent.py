"""The Evidence Agent: finds what World Bank project documents say about a question.

It reads a Swahili question about Tanzania or Kenya, searches completion reports and
reviews, reads the relevant passages, and finishes by calling report_evidence with a
Swahili answer, the passages it relied on and each source's outcome rating.

The report is checked against what the tools returned in this run: passages and
documents the tools never returned are dropped and listed as unknown, so the
Verification Agent only ever sees real evidence.

route sets which query orders the passages: "translated" uses the model's English
focus, "swahili" uses the original question. See docs/decisions/0003.
"""

import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from devaccess.agents.loop import LoopOutcome, LoopSpec, run_loop
from devaccess.agents.model import LiteLLMClient, ModelClient
from devaccess.retrieval.chunking import Chunk
from devaccess.retrieval.embedder import Embedder, get_default_embedder
from devaccess.retrieval.passage_cache import PassageCache, configured_passage_cache
from devaccess.retrieval.ranking import Ranker, rank_chunks
from devaccess.tools.documents import build_document_tools
from devaccess.tools.evidence_store import EvidenceStore
from devaccess.tools.iati import build_iati_tools
from devaccess.tools.registry import tool_schema
from devaccess.tools.snapshot import source_tool_enabled

logger = logging.getLogger(__name__)

MAX_ITERATIONS: int = 8
MAX_BUDGET_USD: float = 0.05
REPORT_TOOL: str = "report_evidence"
ROUTES: tuple[str, ...] = ("translated", "swahili")
MISSING_REASONS: tuple[str, ...] = ("none", "not_found", "not_relevant", "tool_error")
# What the result can carry: the model's reasons plus "stopped", set when a ceiling ends the run.
RESULT_MISSING_REASONS: tuple[str, ...] = (*MISSING_REASONS, "stopped")
RATING_CHOICES: tuple[str, ...] = (
    "highly satisfactory",
    "satisfactory",
    "moderately satisfactory",
    "moderately unsatisfactory",
    "unsatisfactory",
    "highly unsatisfactory",
    "not stated",
)

SYSTEM_PROMPT: str = """You are the Evidence Agent for DevAccess. You find what World Bank \
project documents say about development projects in Tanzania and Kenya. Questions arrive \
in Swahili.

Rules:
1. Every claim must come from a document you found with the tools. Never answer from memory.
2. Work out the country, the project or topic, and what the question wants: an outcome \
rating, lessons, or what worked or failed. Search with search_documents using short English \
keywords: the project name if one is given, otherwise the topic.
3. Search results include each document's abstract, which usually states the rating. Use \
read_passages for lessons, reasons, or results the abstract does not cover. If \
search_project_results is available, use it for UN or donor projects that World Bank documents \
do not cover.
4. If a search finds nothing relevant, try once more with broader or different keywords. \
If there is still nothing, report that the evidence is missing. Do not guess.
5. If a project was rated unsatisfactory or moderately unsatisfactory, say so plainly. \
Never present a failed project as a success.
6. Be efficient: you have a small step budget.

Finish by calling report_evidence exactly once. answer_sw is a short answer in Swahili that \
names each project and document it relies on. passage_ids lists the passage_id values from \
read_passages that support the answer. sources lists every document you relied on, with its \
outcome rating as the document states it, or "not stated". If no relevant evidence exists, \
set evidence_missing to true and give missing_reason."""

REPORT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REPORT_TOOL,
        "description": "Give the final answer and the evidence it rests on. Call once, last.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer_sw": {"type": "string", "description": "The answer in Swahili."},
                "evidence_missing": {
                    "type": "boolean",
                    "description": "True if no relevant evidence was found.",
                },
                "missing_reason": {
                    "type": "string",
                    "enum": list(MISSING_REASONS),
                    "description": "Why evidence is missing, or 'none'.",
                },
                "passage_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "passage_id values that support the answer.",
                },
                "sources": {
                    "type": "array",
                    "description": "Every document relied on.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "doc_id": {"type": "string"},
                            "rating": {"type": "string", "enum": list(RATING_CHOICES)},
                        },
                        "required": ["doc_id", "rating"],
                    },
                },
            },
            "required": [
                "answer_sw",
                "evidence_missing",
                "missing_reason",
                "passage_ids",
                "sources",
            ],
        },
    },
}


@dataclass
class EvidenceAgentResult:
    """What one run produced. This is the interface the Supervisor reads."""

    answer_sw: str = ""
    evidence_missing: bool = True
    missing_reason: str = "none"
    passages: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    unknown_passage_ids: list[str] = field(default_factory=list)
    unknown_source_ids: list[str] = field(default_factory=list)
    route: str = "translated"
    stop_reason: str = "reported"
    steps: int = 0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-friendly dict."""
        return asdict(self)


def _make_ranker(
    get_embedder: Callable[[], Embedder],
    route: str,
    question_sw: str,
    passage_cache: PassageCache | None = None,
) -> Ranker:
    """Build the ranker for a route. The embedder loads only when passages are read."""

    def rank(chunks: list[Chunk], focus: str) -> list[tuple[Chunk, float]]:
        embed_query = focus if route == "translated" else question_sw
        return rank_chunks(
            chunks,
            bm25_query=focus,
            embed_query=embed_query,
            embedder=get_embedder(),
            passage_cache=passage_cache,
        )

    return rank


def _user_message(
    question_sw: str,
    request_en: str | None,
) -> str:
    if not request_en:
        return question_sw
    return (
        f"Swahili question:\n{question_sw}\n\nEnglish request from the Query Agent:\n{request_en}"
    )


def _resolve_passages(
    ids: list[Any],
    store: EvidenceStore,
) -> tuple[list[dict[str, Any]], list[str]]:
    keys = [str(i) for i in ids]
    known = [store.passages[k] for k in keys if k in store.passages]
    return known, [k for k in keys if k not in store.passages]


def _resolve_sources(
    reported: list[Any],
    store: EvidenceStore,
) -> tuple[list[dict[str, Any]], list[str]]:
    sources: list[dict[str, Any]] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for item in reported:
        entry = item if isinstance(item, dict) else {}
        doc = store.documents.get(str(entry.get("doc_id")))
        if doc is None:
            unknown.append(str(entry.get("doc_id")))
            continue
        if doc["doc_id"] in seen:
            continue
        seen.add(doc["doc_id"])
        rating = str(entry.get("rating") or "not stated").strip().lower()
        fields = ("doc_id", "title", "doc_type", "date")
        sources.append({**{k: doc[k] for k in fields}, "rating": rating})
    return sources, unknown


def _missing_reason(
    outcome: LoopOutcome,
    report: dict[str, Any],
    is_missing: bool,
) -> str:
    if outcome.report is None:
        return "stopped"
    if not is_missing:
        return "none"
    claimed = str(report.get("missing_reason", "none"))
    if report.get("evidence_missing") is False and claimed == "none":
        return "not_found"
    return claimed


def _build_result(
    outcome: LoopOutcome,
    store: EvidenceStore,
    route: str,
) -> EvidenceAgentResult:
    report = outcome.report or {}
    passages, unknown_passages = _resolve_passages(list(report.get("passage_ids") or []), store)
    sources, unknown_sources = _resolve_sources(list(report.get("sources") or []), store)
    is_missing = report.get("evidence_missing") is not False or not (passages or sources)
    return EvidenceAgentResult(
        answer_sw=str(report.get("answer_sw", "")),
        evidence_missing=is_missing,
        missing_reason=_missing_reason(outcome, report, is_missing),
        passages=passages,
        sources=sources,
        unknown_passage_ids=unknown_passages,
        unknown_source_ids=unknown_sources,
        route=route,
        stop_reason=outcome.stop_reason,
        steps=outcome.steps,
        cost_usd=outcome.cost_usd,
        prompt_tokens=outcome.prompt_tokens,
        completion_tokens=outcome.completion_tokens,
        latency_s=outcome.latency_s,
        tool_trace=outcome.tool_trace,
    )


def run_evidence_agent(
    question_sw: str,
    request_en: str | None = None,
    route: str = "translated",
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    client: ModelClient | None = None,
    embedder: Embedder | None = None,
    passage_cache: PassageCache | None = None,
) -> EvidenceAgentResult:
    """Answer the document part of one question.

    Args:
        question_sw: The user's question in Swahili.
        request_en: Optional standalone English request from the Query Agent.
        route: "translated" or "swahili": which query orders the passages.
        max_iterations: Hard ceiling on model calls.
        max_budget_usd: Stop once estimated spend reaches this.
        client: Model client. Defaults to LiteLLM with DEVACCESS_MODEL.
        embedder: Embedder. Defaults to BGE-M3, loaded on first use.
        passage_cache: Optional precomputed vectors for the chosen embedder.

    Returns:
        The result. When a ceiling stops the run before a report, evidence_missing is
        true and stop_reason says which ceiling.

    Raises:
        ValueError: If the route is unknown or the question is empty.
    """
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, got {route!r}")
    if not question_sw.strip():
        raise ValueError("question_sw is empty")
    # LiteLLMClient loads .env, so create it before reading IATI_API_KEY below.
    model_client = client or LiteLLMClient()
    store = EvidenceStore()
    get_embedder = (lambda: embedder) if embedder is not None else get_default_embedder
    if passage_cache is None and embedder is None:
        passage_cache = configured_passage_cache()
    ranker = _make_ranker(get_embedder, route, question_sw, passage_cache)
    tools = build_document_tools(store, ranker)
    iati_key = os.getenv("IATI_API_KEY", "")
    if source_tool_enabled("iati", bool(iati_key)):
        tools = {**tools, **build_iati_tools(store, iati_key)}
    spec = LoopSpec(
        system_prompt=SYSTEM_PROMPT,
        tools=tools,
        tool_schemas=[tool_schema(fn) for fn in tools.values()],
        finish_schema=REPORT_SCHEMA,
    )
    outcome = run_loop(
        spec,
        _user_message(question_sw, request_en),
        model_client,
        max_iterations,
        max_budget_usd,
    )
    logger.info(f"evidence agent {route}: {outcome.stop_reason}, {outcome.steps} steps")
    return _build_result(outcome, store, route)
