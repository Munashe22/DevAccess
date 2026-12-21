"""LangGraph orchestration with shared limits and evidence-bound final answers."""

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from devaccess.agents.answer_generation import draft_claims, render_answer
from devaccess.agents.contracts import (
    Claim,
    ConversationState,
    EvidenceRecord,
    QueryPlan,
    Subtask,
    SupervisorResult,
    VerificationResult,
)
from devaccess.agents.data_agent import run_data_agent
from devaccess.agents.evidence_agent import run_evidence_agent
from devaccess.agents.loop import InvalidReport, LimitReached, MeteredClient
from devaccess.agents.model import LiteLLMClient, ModelClient
from devaccess.agents.query_agent import run_query_agent
from devaccess.agents.verification_agent import run_verification_agent
from devaccess.turn_runtime import TurnTimeout, measure, remaining_timeout, turn_deadline

logger = logging.getLogger(__name__)


MAX_ITERATIONS: int = 16


MAX_BUDGET_USD: float = 0.05

DOCUMENT_GUIDANCE: str = """Retrieval guidance: search the World Bank catalogue using
only the named project's title or a few distinctive topic words. The country parameter
already applies the country filter. Use the doc_type parameter for icr/review rather
than adding ICR, ICRR, lessons learned, outcome rating, years, or report to the search
keywords. Prefer the completion report for that named project; use its review as
additional evidence when useful. If the first query finds nothing, shorten it instead
of adding more words. Read passages focused on the requested lessons or outcome when
the abstract is not enough. Do not substitute project training for lessons learned.
For an indicator-topic search with no named project, search the supplied sector too:
completion reports may use a broad sector title rather than the exact indicator name.
Do not switch to unrelated projects just because they mention that indicator."""


class TurnState(TypedDict):
    """Routing state; the run-local session owns evidence and the shared meter."""

    next_node: str


def _record(
    kind: str,
    payload: dict[str, Any],
) -> EvidenceRecord:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return EvidenceRecord(f"{kind}:{digest}", kind, payload)


def _sdg(
    body: dict[str, Any],
) -> list[EvidenceRecord]:
    if body.get("ambiguous_dimensions"):
        return []
    if body.get("gap") is True:
        return [_record("gap", body)]
    rows = [*body.get("values", []), body.get("requested_year_value"), body.get("latest")]
    records = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            continue
        payload = {
            "source": "sdg",
            "series": body["series"],
            "country": body["country"],
            "region": "national",
            "description": body.get("description", ""),
            "filters_applied": body.get("filters_applied", {}),
            "latest_available": (body.get("latest") or {}).get("year"),
            **row,
        }
        records.append(_record("data", payload))
    return records


def _climate(
    body: dict[str, Any],
) -> list[EvidenceRecord]:
    records = []
    for month, value in body.get("months", {}).items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            continue
        records.append(
            _record(
                "data",
                {
                    "source": "cckp",
                    "place_code": body["geography_code"],
                    "country": body["country"],
                    "region": body["region"],
                    "variable": body["variable"],
                    "period": body["period"],
                    "month": month,
                    "value": value,
                    "units": "mm" if body["variable"] == "pr" else "degrees C",
                    "label": body.get("label", ""),
                },
            )
        )
    return records


def _collect_evidence(
    tool_results: list[dict[str, Any]],
) -> list[EvidenceRecord]:
    """Normalize observed replies, excluding errors and unresolved subgroup results.

    Args:
        tool_results: Actual tool messages captured before worker model calls.

    Returns:
        Deduplicated records. A source title alone is not supporting text.
    """
    # Read actual tool replies, not the worker's potentially invented finish report.
    records: list[EvidenceRecord] = []
    for item in tool_results:
        body = item["result"]
        if body.get("error"):
            continue
        name = item["name"]
        if name == "get_sdg_data":
            records.extend(_sdg(body))
        elif name == "get_climate_monthly":
            records.extend(_climate(body))
        elif name == "search_documents":
            records.extend(
                _record("document", d) for d in body.get("documents", []) if d.get("abstract")
            )
        elif name == "read_passages":
            records.extend(_record("passage", p) for p in body.get("passages", []) if p.get("text"))
        elif name == "search_project_results":
            records.extend(
                _record("document", p) for p in body.get("projects", []) if p.get("results")
            )
    return list({r.evidence_id: r for r in records}.values())


def _update_state(
    state: ConversationState,
    plan: QueryPlan | None,
    question: str,
    answer: str,
    source_ids: list[str],
    max_turns: int = 3,
    max_chars: int = 4000,
) -> ConversationState:
    """Return a bounded copy updated only with this turn's question and answer.

    Args:
        state: Current conversation, left unchanged.
        plan: Resolved context, if planning succeeded.
        question: Original user turn.
        answer: Rendered answer, never an unchecked worker draft.
        source_ids: IDs used in this answer.
        max_turns: Number of question-answer pairs retained.
        max_chars: Maximum characters per historical message.

    Returns:
        An independent state safe to store for the next turn.
    """
    if max_turns < 1 or max_chars < 1:
        raise ValueError("memory limits must be positive")
    result = deepcopy(state)
    # Keep the last resolved context while waiting for a clarification from the user.
    if plan is not None and not plan.clarification_sw and not plan.out_of_scope:
        for key in ("place", "domain", "topic", "period"):
            setattr(result, key, getattr(plan, key))
    result.history.extend(
        [
            {"role": "user", "content": question[:max_chars]},
            {"role": "assistant", "content": answer[:max_chars]},
        ]
    )
    result.history = result.history[-2 * max_turns :]
    result.source_ids = list(dict.fromkeys([*result.source_ids, *source_ids]))[-30:]
    return result


def _source_outputs(
    claims: list[Claim],
    verification: VerificationResult,
    evidence: list[EvidenceRecord],
) -> dict[str, Any]:
    # Only approved claims decide which values and sources reach the final result.
    accepted = [c for c in claims if verification.verdicts.get(c.claim_id) == "supported"]
    used = {key for claim in accepted for key in claim.evidence_ids}
    records = [e for e in evidence if e.evidence_id in used]
    ratings = {key: value for c in accepted for key, value in c.ratings.items()}
    sources = {}
    for record in records:
        doc = record.payload
        if record.kind not in ("document", "passage"):
            continue
        doc_id = doc["doc_id"]
        sources[doc_id] = {key: doc.get(key, "") for key in ("doc_id", "title", "doc_type", "date")}
        sources[doc_id]["rating"] = ratings.get(doc_id, "not stated")
    return {
        "values": [e.payload for e in records if e.kind == "data"],
        "passages": [e.payload for e in records if e.kind == "passage"],
        "sources": list(sources.values()),
        "data_missing": any(e.kind == "gap" for e in records),
        "supporting_evidence": records,
    }


class ConversationMemory:
    """Session-local store. Restarting the process clears it; no disk persistence."""

    def __init__(
        self,
    ) -> None:
        self._states: dict[str, ConversationState] = {}

    def get(
        self,
        conversation_id: str,
    ) -> ConversationState:
        """Read a copy, creating empty context for an unseen conversation ID."""
        if not conversation_id.strip():
            raise ValueError("conversation_id is empty")
        return deepcopy(self._states.get(conversation_id, ConversationState(conversation_id)))

    def put(
        self,
        state: ConversationState,
    ) -> None:
        """Store a copy so caller mutations cannot change another turn's context."""
        self._states[state.conversation_id] = deepcopy(state)

    def reset(
        self,
        conversation_id: str,
    ) -> None:
        """Forget one conversation without affecting the others."""
        self._states.pop(conversation_id, None)


@dataclass
class _Session:
    question: str
    context: ConversationState
    meter: MeteredClient
    route: str
    data_runner: Callable[..., Any]
    evidence_runner: Callable[..., Any]
    completion_budget_fraction: float = 0.25
    plan: QueryPlan | None = None
    pending: list[Subtask] = field(default_factory=list)
    attempted: set[tuple[str, str]] = field(default_factory=set)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    verification: VerificationResult = field(default_factory=VerificationResult)
    trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stop_reason: str = "reported"
    draft_feedback: dict[str, Any] = field(default_factory=dict)
    revision_attempted: bool = False

    def guard(
        self,
        node: Callable[[TurnState], dict[str, str]],
    ) -> Callable[[TurnState], dict[str, str]]:
        def guarded(state: TurnState) -> dict[str, str]:
            try:
                with measure(f"{node.__name__}_s"):
                    remaining_timeout(math.inf)
                    result = node(state)
                    remaining_timeout(math.inf)
                    return result
            except TurnTimeout:
                self.stop_reason = "timeout"
            except LimitReached as exc:
                self.stop_reason = str(exc)
            except Exception as exc:  # Fail closed; never display an unchecked draft.
                logger.warning("supervisor %s failed: %s", node.__name__, type(exc).__name__)
                self.errors.append(f"{node.__name__}: {type(exc).__name__}")
                if isinstance(exc, InvalidReport):
                    logger.warning("invalid finish report: %s", str(exc)[:500])
                self.stop_reason = "error"
            return {"next_node": END}

        return guarded

    def query(
        self,
        state: TurnState,
    ) -> dict[str, str]:
        self.plan = run_query_agent(self.question, self.context, self.meter)
        self.pending = self.plan.tasks
        if self.plan.clarification_sw:
            self.stop_reason = "clarification"
            return {"next_node": END}
        if self.plan.out_of_scope:
            self.stop_reason = "out_of_scope"
            return {"next_node": END}
        return {"next_node": "retrieve"}

    def retrieve(
        self,
        state: TurnState,
    ) -> dict[str, str]:
        for index, task in enumerate(self.pending):
            key = (task.kind, " ".join(task.request_en.lower().split()))
            if key in self.attempted:
                continue
            # Reserve draft + verification calls and at least one per remaining task.
            available = self.meter.max_iterations - self.meter.steps - 2
            available -= len(self.pending) - index - 1
            if available < 1:
                self.stop_reason = "step_limit"
                break
            remaining = self.meter.max_budget_usd - self.meter.cost_usd
            if remaining <= 0:
                raise LimitReached("budget")
            # Keep an estimated allowance for drafting and checking the answer.
            reserve = self.meter.max_budget_usd * self.completion_budget_fraction
            worker_budget = (remaining - reserve) / (len(self.pending) - index)
            if worker_budget <= 0:
                self.stop_reason = "retrieval_budget"
                break
            self.attempted.add(key)
            self._worker(task, min(8, available), worker_budget)
        self.evidence = _collect_evidence(self.meter.tool_results)
        if not self.evidence:
            if self.stop_reason == "reported":
                self.stop_reason = "insufficient_evidence"
            return {"next_node": END}
        return {"next_node": "draft"}

    def _worker(
        self,
        task: Subtask,
        steps: int,
        budget: float,
    ) -> None:
        kwargs = {"client": self.meter, "max_iterations": steps, "max_budget_usd": budget}
        try:
            if task.kind == "data":
                result = self.data_runner(task.request_en, **kwargs)
            else:
                result = self.evidence_runner(
                    self.question,
                    request_en=f"{task.request_en}\nSector: {self.plan.domain if self.plan else ''}"
                    f"\n\n{DOCUMENT_GUIDANCE}",
                    route=self.route,
                    **kwargs,
                )
            self.trace.append(
                {
                    "kind": task.kind,
                    "request_en": task.request_en,
                    "stop_reason": result.stop_reason,
                    "tool_trace": result.tool_trace,
                }
            )
        except (LimitReached, TurnTimeout):
            raise
        except Exception as exc:
            self.errors.append(f"{task.kind}: {type(exc).__name__}")
            self.trace.append(
                {"kind": task.kind, "request_en": task.request_en, "stop_reason": "error"}
            )

    def draft(
        self,
        state: TurnState,
    ) -> dict[str, str]:
        assert self.plan is not None
        claims = draft_claims(
            self.question, self.plan, self.evidence, self.meter, self.draft_feedback
        )
        # Replace claims and verdicts together, only after drafting succeeds.
        self.claims = claims
        self.verification = VerificationResult()
        self.draft_feedback = {}
        return {"next_node": "verify"}

    def verify(
        self,
        state: TurnState,
    ) -> dict[str, str]:
        assert self.plan is not None
        self.verification = run_verification_agent(
            self.question, self.plan, self.claims, self.evidence, self.meter
        )
        # A bad draft can need correction, rather than another API search.
        rejected = any(v != "supported" for v in self.verification.verdicts.values())
        if rejected and not self.revision_attempted:
            if self.meter.steps + 2 <= self.meter.max_iterations:
                self.revision_attempted = True
                self.draft_feedback = {
                    "previous_claims": [asdict(c) for c in self.claims],
                    "verification": asdict(self.verification),
                    "instruction": "Correct rejected claims using the supplied evidence. "
                    "Omit unsupported extras. Return the complete replacement answer.",
                }
                return {"next_node": "draft"}
        self.pending = [
            t
            for t in self.verification.retry_tasks
            if (t.kind, " ".join(t.request_en.lower().split())) not in self.attempted
        ]
        if self.pending and self.meter.steps + 3 <= self.meter.max_iterations:
            if self.meter.cost_usd < self.meter.max_budget_usd:
                return {"next_node": "retrieve"}
        all_supported = bool(self.claims) and all(
            self.verification.verdicts.get(c.claim_id) == "supported" for c in self.claims
        )
        incomplete_workers = any(t["stop_reason"] != "reported" for t in self.trace)
        if not all_supported or self.verification.retry_tasks or self.errors or incomplete_workers:
            if self.stop_reason == "reported":
                self.stop_reason = "partial" if all_supported else "insufficient_evidence"
        return {"next_node": END}


def _run_graph(
    session: _Session,
) -> None:
    graph = StateGraph(TurnState)
    names = ("query", "retrieve", "draft", "verify")
    routes = {name: name for name in names} | {END: END}
    for name in names:
        graph.add_node(name, session.guard(getattr(session, name)))
        graph.add_conditional_edges(name, lambda state: state["next_node"], routes)
    graph.set_entry_point("query")
    graph.compile().invoke(
        {"next_node": "query"}, {"recursion_limit": session.meter.max_iterations * 4 + 10}
    )


def _result(
    session: _Session,
    started: float,
) -> SupervisorResult:
    outputs = _source_outputs(session.claims, session.verification, session.evidence)
    answer = render_answer(
        session.claims,
        session.verification,
        session.evidence,
        partial=session.stop_reason != "reported",
    )
    if session.stop_reason == "clarification" and session.plan:
        answer = session.plan.clarification_sw
    if session.stop_reason == "out_of_scope":
        answer = "Ninajibu maswali ya maendeleo kuhusu Tanzania na Kenya pekee."
    context = _update_state(
        session.context,
        session.plan,
        session.question,
        answer,
        [s["doc_id"] for s in outputs["sources"]],
    )
    doc_requested = session.plan and any(t.kind == "documents" for t in session.plan.tasks)
    return SupervisorResult(
        answer_sw=answer,
        **outputs,
        evidence_missing=bool(doc_requested and not outputs["sources"]),
        plan=session.plan,
        claims=session.claims,
        verification=session.verification,
        state=context,
        stop_reason=session.stop_reason,
        steps=session.meter.steps,
        cost_usd=session.meter.cost_usd,
        prompt_tokens=session.meter.prompt_tokens,
        completion_tokens=session.meter.completion_tokens,
        latency_s=time.perf_counter() - started,
        model_latency_s=session.meter.model_latency_s,
        tool_trace=session.trace,
        errors=session.errors,
        configuration={
            "model": getattr(session.meter.client, "model", type(session.meter.client).__name__),
            "route": session.route,
            "max_iterations": session.meter.max_iterations,
            "max_budget_usd": session.meter.max_budget_usd,
            "completion_budget_fraction": session.completion_budget_fraction,
            "input_usd_per_token": getattr(session.meter.client, "_input_rate", None),
            "output_usd_per_token": getattr(session.meter.client, "_output_rate", None),
            "reasoning_effort": getattr(session.meter.client, "reasoning_effort", None),
            "verification_reasoning_effort": os.getenv("DEVACCESS_VERIFICATION_REASONING_EFFORT"),
            "embedding_device": os.getenv("DEVACCESS_EMBED_DEVICE", "auto"),
            "embedding_batch_size": os.getenv("DEVACCESS_EMBED_BATCH_SIZE", "16"),
        },
    )


def run_supervisor(
    question_sw: str,
    state: ConversationState | None = None,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    client: ModelClient | None = None,
    route: str = "translated",
    data_runner: Callable[..., Any] = run_data_agent,
    evidence_runner: Callable[..., Any] = run_evidence_agent,
    completion_budget_fraction: float = 0.25,
    max_seconds: float | None = None,
) -> SupervisorResult:
    """Answer one turn with explicit memory and a shared model-call/spend ceiling.

    Args:
        question_sw: Original user question, never evaluation reference fields.
        state: Previous turn's state, or None for an independent question.
        max_iterations: Total model decisions across every worker and graph node.
        max_budget_usd: Estimated dollar ceiling checked before each model call.
        client: Optional model client for reproducible offline tests.
        route: Existing Evidence Agent's translated or swahili ranking route.
        data_runner: Existing Data Agent, injectable for isolated tests.
        evidence_runner: Existing Evidence Agent, injectable for isolated tests.
        completion_budget_fraction: Fraction of the turn budget reserved for answering.
        max_seconds: Optional time budget for the turn. Local operations check it
            between calls and may finish a batch before stopping.

    Returns:
        Checked answer, updated state, evidence used and complete turn accounting.
        One completed model call can overshoot the estimated dollar ceiling.
    """
    if not question_sw.strip():
        raise ValueError("question_sw is empty")
    if route not in ("translated", "swahili"):
        raise ValueError("unknown evidence route")
    if not math.isfinite(completion_budget_fraction) or not 0 <= completion_budget_fraction < 1:
        raise ValueError("completion_budget_fraction must be finite and in [0, 1)")
    started = time.perf_counter()
    with turn_deadline(max_seconds):
        # Validate ceilings before constructing a provider client.
        meter = MeteredClient(client, max_iterations, max_budget_usd)
        meter.client = client or LiteLLMClient()
        session = _Session(
            question_sw,
            state or ConversationState("single"),
            meter,
            route,
            data_runner,
            evidence_runner,
            completion_budget_fraction=completion_budget_fraction,
        )
        _run_graph(session)
    return _result(session, started)
