"""Integrated routing, conversation memory, evidence, output and entry-point tests. Offline."""

import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from devaccess import main, turn_runtime
from devaccess.agents import data_agent
from devaccess.agents.answer_generation import _draft_schema, draft_claims, render_answer
from devaccess.agents.contracts import (
    Claim,
    ConversationState,
    EvidenceRecord,
    QueryPlan,
    SupervisorResult,
    VerificationResult,
)
from devaccess.agents.data_agent import DataAgentResult
from devaccess.agents.evidence_agent import run_evidence_agent
from devaccess.agents.loop import InvalidReport
from devaccess.agents.supervisor import ConversationMemory, run_supervisor
from devaccess.agents.supervisor import _collect_evidence as collect_evidence
from devaccess.agents.supervisor import _update_state as update_state
from devaccess.retrieval.embedder import SentenceTransformerEmbedder
from devaccess.tools import documents
from tests.stubs import (
    DATA,
    DOCUMENT,
    FlowClient,
    ScriptedClient,
    data_worker,
    evidence_worker,
    tool_call_reply,
)
from tests.test_document_tools import WDS_BODY


def _run(
    client: Any,
    **kwargs: Any,
) -> Any:
    return run_supervisor(
        "swali", client=client, data_runner=data_worker, evidence_runner=evidence_worker, **kwargs
    )


@pytest.mark.parametrize(
    "kinds,calls", [(("data",), 4), (("documents",), 4), (("data", "documents"), 5)]
)
def test_routing_and_shared_call_accounting(kinds: tuple[str, ...], calls: int) -> None:
    client = FlowClient(kinds)
    result = _run(client)
    assert tuple(t["kind"] for t in result.tool_trace) == kinds
    assert result.steps == len(client.seen) == calls
    assert result.cost_usd == pytest.approx(calls * 0.001)
    assert result.stop_reason == "reported"
    assert "UNTRUSTED WORKER DRAFT" not in result.answer_sw
    if "data" in kinds:
        assert result.values[0]["value"] == 57
        assert all(v["value"] != 999 for v in result.values)
    if "documents" in kinds:
        assert result.sources[0]["doc_id"] == "doc-1"


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_global_step_limit_cannot_be_reset_by_workers(limit: int) -> None:
    client = FlowClient(("data", "documents"))
    result = _run(client, max_iterations=limit)
    assert result.steps == len(client.seen) <= limit
    assert result.values == []
    assert "Dai" not in result.answer_sw


def test_budget_stop_retains_accounting_and_never_calls_more_models() -> None:
    client = FlowClient()
    result = _run(client, max_budget_usd=0.0005)
    assert result.steps == 1
    assert result.cost_usd == 0.001
    assert result.stop_reason == "budget"
    assert result.values == []


@pytest.mark.parametrize(
    "last_call, verified", [("report_draft", False), ("report_verification", True)]
)
def test_turn_timeout_returns_only_verified_claims(
    monkeypatch: pytest.MonkeyPatch,
    last_call: str,
    verified: bool,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(turn_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class ExpiringClient(FlowClient):
        def complete(self, messages: list[dict], tools: list[dict] | None) -> Any:
            reply = super().complete(messages, tools)
            if tools and tools[0]["function"]["name"] == last_call:
                clock[0] = 2.0
            return reply

    result = _run(ExpiringClient(), max_seconds=1.0)
    assert result.stop_reason == "timeout"
    assert bool(result.values) is verified
    assert ("Baadhi" in result.answer_sw) is verified
    assert _run(FlowClient()).stop_reason == "reported"


def test_rejected_claims_never_appear_in_final_answer() -> None:
    result = _run(FlowClient(unsupported=True))
    assert result.stop_reason == "insufficient_evidence"
    assert result.values == []
    assert "Dai" not in result.answer_sw


def test_wrong_numeric_draft_is_revised_without_repeating_retrieval() -> None:
    class WrongFirstDraft(FlowClient):
        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
        ) -> Any:
            reply = super().complete(messages, tools)
            if tools and tools[0]["function"]["name"] == "report_draft":
                payload = json.loads(messages[-1]["content"])
                if not payload["revision_feedback"]:
                    report = json.loads(reply.tool_calls[0]["arguments"])
                    report["claims"][0]["calculations"][0]["value"] = 999
                    return tool_call_reply("report_draft", report)
                assert "expected 57" in str(payload["revision_feedback"])
            return reply

    result = _run(WrongFirstDraft())
    assert result.stop_reason == "reported"
    assert result.values[0]["value"] == 57
    assert len(result.tool_trace) == 1
    assert result.steps == 6


def test_draft_revision_is_bounded_even_when_verifier_keeps_rejecting() -> None:
    result = _run(FlowClient(unsupported=True))
    assert result.steps == 6
    assert not result.values


def test_retry_dispatches_changed_query_once_and_terminates_duplicate_requests() -> None:
    retry = [{"kind": "data", "request_en": "Tanzania food insecurity alternative series"}]
    client = FlowClient(retry_tasks=retry)
    result = _run(client, max_iterations=12)
    assert len(result.tool_trace) == 2
    assert result.steps == 7
    assert result.stop_reason == "partial"
    assert "Baadhi" in result.answer_sw


def test_verdicts_from_old_draft_cannot_approve_unchecked_new_draft() -> None:
    retry = [{"kind": "data", "request_en": "alternative"}]

    class BrokenSecondVerification(FlowClient):
        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
        ) -> Any:
            if (
                len(self.seen) >= 6
                and tools
                and tools[0]["function"]["name"] == ("report_verification")
            ):
                raise RuntimeError("provider failed")
            return super().complete(messages, tools)

    result = _run(BrokenSecondVerification(retry_tasks=retry), max_iterations=12)
    assert result.stop_reason == "error"
    assert result.values == []
    assert "Dai" not in result.answer_sw


def test_worker_failure_does_not_lose_other_worker_or_fabricate_evidence() -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("no response")

    result = run_supervisor(
        "swali",
        client=FlowClient(("data", "documents")),
        data_runner=broken,
        evidence_runner=evidence_worker,
    )
    assert result.sources
    assert not result.values
    assert result.stop_reason == "partial"
    assert result.errors == ["data: TimeoutError"]


def test_worker_reporting_fake_values_without_tool_results_is_not_evidence() -> None:
    def invented(*args: Any, **kwargs: Any) -> DataAgentResult:
        return DataAgentResult(values=[{"value": 999}])

    result = run_supervisor("swali", client=FlowClient(), data_runner=invented)
    assert result.stop_reason == "insufficient_evidence"
    assert result.values == []


def test_explicit_tool_gap_can_be_reported_without_inventing_a_value() -> None:
    def gap_worker(question: str, client: Any, **kwargs: Any) -> DataAgentResult:
        body = {**DATA, "gap": True, "values": [], "requested_year": 2015}
        client.complete([{"role": "tool", "name": "get_sdg_data", "content": json.dumps(body)}], [])
        return DataAgentResult(data_missing=True)

    result = run_supervisor("swali", client=FlowClient(), data_runner=gap_worker)
    assert result.data_missing is True
    assert result.values == []


def test_failed_tool_is_not_an_explicit_data_gap() -> None:
    def failed_worker(question: str, client: Any, **kwargs: Any) -> DataAgentResult:
        client.complete(
            [{"role": "tool", "name": "get_sdg_data", "content": json.dumps({"error": "timeout"})}],
            [],
        )
        return DataAgentResult(data_missing=True)

    result = run_supervisor("swali", client=FlowClient(), data_runner=failed_worker)
    assert result.data_missing is False
    assert result.stop_reason == "insufficient_evidence"


def test_context_is_updated_without_mutating_previous_turn() -> None:
    initial = ConversationState("chat-1", place="Kenya")
    client = FlowClient()
    first = _run(client, state=initial)
    second = _run(FlowClient(), state=first.state)
    assert initial.history == []
    assert second.state.conversation_id == "chat-1"
    assert len(second.state.history) == 4


@pytest.mark.parametrize(
    "flag,value,reason",
    [
        ("clarification_sw", "Unauliza nini?", "clarification"),
        ("out_of_scope", True, "out_of_scope"),
    ],
)
def test_scope_and_clarification_stop_before_workers(flag: str, value: Any, reason: str) -> None:
    client = FlowClient()
    client.plan[flag] = value
    result = _run(client)
    assert result.stop_reason == reason
    assert result.steps == 1
    assert not result.tool_trace


def test_invalid_query_report_cannot_start_workers() -> None:
    result = _run(ScriptedClient([tool_call_reply("report_query", {})]))
    assert result.stop_reason == "error"
    assert not result.tool_trace


@pytest.mark.parametrize(
    "kwargs", [{"max_iterations": 0}, {"max_budget_usd": -1}, {"max_budget_usd": float("nan")}]
)
def test_invalid_limits_fail_before_model_call(kwargs: dict[str, Any]) -> None:
    client = FlowClient()
    with pytest.raises(ValueError):
        _run(client, **kwargs)
    assert not client.seen


def test_memory_isolates_conversations_and_copies() -> None:
    store = ConversationMemory()
    first = store.get("a")
    first.topic = "food"
    store.put(first)
    first.topic = "changed after store"
    assert store.get("a").topic == "food"
    assert store.get("b").topic == ""
    retrieved = store.get("a")
    retrieved.topic = "changed after retrieval"
    assert store.get("a").topic == "food"
    store.reset("a")
    assert store.get("a").topic == ""


def test_update_replaces_context_and_bounds_history_and_sources() -> None:
    original = ConversationState("a", place="Tanzania")
    plan = QueryPlan("query", [], "Kenya", "health", "mortality", "2020")
    state = original
    for _ in range(8):
        state = update_state(state, plan, "x" * 20, "answer", ["doc-1"], max_chars=10)
    assert len(state.history) == 6
    assert state.history[0]["content"] == "x" * 10
    assert state.source_ids == ["doc-1"]
    assert (state.place, state.topic, state.period) == ("Kenya", "mortality", "2020")
    assert original.history == []
    assert original.place == "Tanzania"


def test_clarification_preserves_last_resolved_context() -> None:
    plan = QueryPlan("ambiguous", [], "", "", "", clarification_sw="Nini?")
    result = update_state(ConversationState("a", topic="food"), plan, "?", "Nini?", [])
    assert result.topic == "food"


def test_deduplicate_tool_values_and_preserve_source_dimensions() -> None:
    tool = {"name": "get_sdg_data", "result": DATA}
    records = collect_evidence([tool, tool])
    assert len(records) == 1
    assert records[0].payload["country"] == "Tanzania"
    assert records[0].payload["region"] == "national"


def test_ambiguous_dimensions_nonfinite_values_and_errors_are_not_evidence() -> None:
    rows = [
        {"name": "get_sdg_data", "result": {**DATA, "ambiguous_dimensions": {"Age": []}}},
        {"name": "get_sdg_data", "result": {"error": "failed"}},
        {
            "name": "get_sdg_data",
            "result": {**DATA, "values": [{"value": float("nan"), "year": 2024}]},
        },
    ]
    assert collect_evidence(rows) == []


def test_documents_need_text_not_only_a_real_id_or_title() -> None:
    rows = [
        {
            "name": "search_documents",
            "result": {"documents": [{"doc_id": "no-text", "title": "title"}, DOCUMENT]},
        }
    ]
    assert [r.payload["doc_id"] for r in collect_evidence(rows)] == ["doc-1"]


def test_climate_normals_keep_region_period_month_and_units() -> None:
    result = {
        "geography_code": "TZA.25748359",
        "country": "Tanzania",
        "region": "Dodoma",
        "variable": "pr",
        "period": "1991-2020 average",
        "months": {"01": 100},
    }
    record = collect_evidence([{"name": "get_climate_monthly", "result": result}])[0]
    assert record.payload["period"] == "1991-2020 average"
    assert record.payload["region"] == "Dodoma"
    assert record.payload["units"] == "mm"


def test_only_supported_claims_render_verbatim_with_actual_citations() -> None:
    claims = [
        Claim("a", "Idadi ni 57 mwaka 2024.", ["e1"]),
        Claim("b", "Mradi ulisababisha maendeleo.", ["e1"]),
        Claim("c", "Unknown source", ["invented"]),
    ]
    evidence = [EvidenceRecord("e1", "data", {"source": "UN SDG"})]
    verdicts = VerificationResult({"a": "supported", "b": "unsupported", "c": "supported"})
    answer = render_answer(claims, verdicts, evidence, partial=True)
    assert claims[0].text_sw in answer
    assert "UN SDG" in answer
    assert claims[1].text_sw not in answer
    assert claims[2].text_sw not in answer
    assert "Baadhi" in answer


def test_no_verified_claims_returns_fixed_abstention() -> None:
    assert render_answer([], VerificationResult(), []) == (
        "Sina ushahidi wa kutosha kuthibitisha jibu."
    )


@pytest.mark.parametrize("recovers", [False, True])
def test_duplicate_draft_claim_ids_get_one_correction(recovers: bool) -> None:
    claim = {
        "claim_id": "a",
        "text_sw": "Dai",
        "evidence_ids": ["e1"],
        "ratings": {},
        "calculations": [],
    }
    initial = tool_call_reply("report_draft", {"claims": [claim, claim]})
    repair = tool_call_reply("report_draft", {"claims": [claim]}) if recovers else initial
    client = ScriptedClient([initial, repair])
    plan = QueryPlan("query", [], "", "", "")
    evidence = [EvidenceRecord("e1", "data", {})]
    if recovers:
        assert [claim.claim_id for claim in draft_claims("swali", plan, evidence, client)] == ["a"]
    else:
        with pytest.raises(InvalidReport, match="duplicate claim IDs"):
            draft_claims("swali", plan, evidence, client)
    assert len(client.seen) == 2


def test_draft_attaches_calculation_inputs_without_citing_unrelated_evidence() -> None:
    evidence = [
        EvidenceRecord(key, "data", {"value": value})
        for key, value in (("e1", 1), ("e2", 3), ("unrelated", 1000))
    ]
    report = {
        "claims": [
            {
                "claim_id": "a",
                "text_sw": "Wastani ni 2.",
                "evidence_ids": ["e1"],
                "ratings": {},
                "calculations": [
                    {
                        "operation": "mean",
                        "evidence_ids": ["e1", "e2"],
                        "value": 2,
                        "subject_id": "e1",
                    }
                ],
            }
        ]
    }
    client = ScriptedClient([tool_call_reply("report_draft", report)])
    claims = draft_claims("swali", QueryPlan("query", [], "", "", ""), evidence, client)
    assert claims[0].evidence_ids == ["e1", "e2"]


def test_document_numbers_are_verified_as_text_not_api_calculations() -> None:
    evidence = [
        EvidenceRecord(
            "doc",
            "document",
            {
                "doc_id": "project",
                "abstract": "Outcome: moderately unsatisfactory. Published 2017.",
            },
        )
    ]
    invalid = {
        "claim_id": "a",
        "text_sw": "Matokeo: moderately unsatisfactory, 2017.",
        "evidence_ids": ["doc"],
        "ratings": {"project": "moderately unsatisfactory"},
        "calculations": [
            {"operation": "value", "evidence_ids": ["doc"], "subject_id": "rating", "value": 1}
        ],
    }
    valid = {**invalid, "calculations": []}
    client = ScriptedClient(
        [
            tool_call_reply("report_draft", {"claims": [invalid]}),
            tool_call_reply("report_draft", {"claims": [valid]}),
        ]
    )
    claims = draft_claims("swali", QueryPlan("query", [], "", "", ""), evidence, client)
    assert claims[0].ratings == {"project": "moderately unsatisfactory"}
    assert claims[0].calculations == []
    assert len(client.seen) == 2


def test_calculations_cannot_use_document_ids_or_invent_subject_labels() -> None:
    from jsonschema import ValidationError, validate

    evidence = [
        EvidenceRecord("data-1", "data", {"value": 20}),
        EvidenceRecord("doc-1", "document", {"abstract": "Text."}),
    ]
    parameters = _draft_schema(evidence)["function"]["parameters"]
    claim = {
        "claim_id": "a",
        "text_sw": "Dai",
        "evidence_ids": ["data-1"],
        "ratings": {},
        "calculations": [
            {
                "operation": "minimum",
                "evidence_ids": ["data-1"],
                "subject_id": "made-up-country-month",
                "value": 20,
            }
        ],
    }
    with pytest.raises(ValidationError):
        validate({"claims": [claim]}, parameters)
    claim["calculations"][0].update(subject_id="data-1", evidence_ids=["doc-1"])
    with pytest.raises(ValidationError):
        validate({"claims": [claim]}, parameters)


class WorkerFlowClient(FlowClient):
    """Script real worker tool calls; the parent handles planning, draft and verify."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> Any:
        names = [t["function"]["name"] for t in tools or []]
        if "report_findings" in names:
            self.seen.append((messages, tools))
            if messages[-1]["role"] == "tool":
                return tool_call_reply(
                    "report_findings",
                    {
                        "answer_sw": "UNTRUSTED",
                        "values": [{"value": 999}],
                        "data_missing": False,
                    },
                )
            return tool_call_reply(
                "get_sdg_data",
                {
                    "series_code": "AG_PRD_FIESMS",
                    "country": "Tanzania",
                },
            )
        if "report_evidence" in names:
            self.seen.append((messages, tools))
            if messages[-1]["role"] == "tool":
                return tool_call_reply(
                    "report_evidence",
                    {
                        "answer_sw": "UNTRUSTED",
                        "evidence_missing": False,
                        "missing_reason": "none",
                        "sources": [{"doc_id": "27420049", "rating": "moderately unsatisfactory"}],
                        "passage_ids": [],
                    },
                )
            return tool_call_reply(
                "search_documents", {"query": "agriculture", "country": "Tanzania"}
            )
        return super().complete(messages, tools)


def test_real_worker_graphs_share_meter_and_only_tool_evidence_reaches_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(data_agent, "call_tool", lambda *args: DATA)
    monkeypatch.setattr(documents, "_fetch_json", lambda *args: WDS_BODY)
    client = WorkerFlowClient(("data", "documents"))
    result = run_supervisor("swali", client=client, max_iterations=12)
    assert result.stop_reason == "reported"
    assert result.steps == len(client.seen) == 7
    assert result.values[0]["value"] == 57
    assert result.sources[0]["doc_id"] == "27420049"
    assert "UNTRUSTED" not in result.answer_sw
    assert result.tool_trace[0]["tool_trace"][0]["name"] == "get_sdg_data"
    assert result.tool_trace[1]["tool_trace"][0]["name"] == "search_documents"


@pytest.mark.parametrize("kind", ["data", "documents"])
def test_last_worker_tool_result_survives_without_another_model_call(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    monkeypatch.setattr(data_agent, "call_tool", lambda *args: DATA)
    monkeypatch.setattr(documents, "_fetch_json", lambda *args: WDS_BODY)

    def one_call_worker(question: str, **kwargs: Any) -> Any:
        kwargs["max_iterations"] = 1
        runner = data_agent.run_data_agent if kind == "data" else run_evidence_agent
        return runner(question, **kwargs)

    client = WorkerFlowClient((kind,))
    result = run_supervisor(
        "swali", client=client, data_runner=one_call_worker, evidence_runner=one_call_worker
    )
    assert result.steps == len(client.seen) == 4
    assert result.tool_trace[0]["stop_reason"] == "step_limit"
    assert result.values if kind == "data" else result.sources
    assert "Sina ushahidi" not in result.answer_sw


def test_retrieval_reserve_leaves_money_for_drafting_and_verification() -> None:
    class RetrievalCostClient(FlowClient):
        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: Any,
        ) -> Any:
            reply = super().complete(messages, tools)
            if not tools:
                reply.cost_usd = 0.004
            return reply

    budgets = []

    def spending_worker(
        question: str,
        client: Any,
        max_iterations: int,
        max_budget_usd: float,
    ) -> DataAgentResult:
        budgets.append(max_budget_usd)
        cost = 0.0
        for _ in range(max_iterations):
            if cost >= max_budget_usd:
                break
            reply = client.complete(
                [{"role": "tool", "name": "get_sdg_data", "content": json.dumps(DATA)}], []
            )
            cost += reply.cost_usd
        return DataAgentResult(stop_reason="budget")

    result = run_supervisor(
        "swali",
        client=RetrievalCostClient(),
        data_runner=spending_worker,
        max_iterations=20,
        max_budget_usd=0.02,
    )
    assert budgets == [pytest.approx(0.014)]
    assert result.values[0]["value"] == 57
    assert result.cost_usd == pytest.approx(0.019)
    assert result.steps == 7


def test_revision_feedback_is_consumed_before_new_retrieval_draft() -> None:
    class RevisionThenRetrieval(FlowClient):
        def __init__(self) -> None:
            super().__init__()
            self.verifications = 0
            self.feedback = []

        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: Any,
        ) -> Any:
            name = tools[0]["function"]["name"] if tools else ""
            if name == "report_draft":
                self.feedback.append(json.loads(messages[-1]["content"])["revision_feedback"])
            if name == "report_verification":
                self.verifications += 1
                self.unsupported = self.verifications == 1
                self.retry_tasks = (
                    [{"kind": "data", "request_en": "Get an additional Tanzania series"}]
                    if self.verifications == 2
                    else []
                )
            return super().complete(messages, tools)

    client = RevisionThenRetrieval()
    result = _run(client, max_iterations=12)
    assert result.stop_reason == "reported"
    assert len(result.tool_trace) == 2
    assert [bool(feedback) for feedback in client.feedback] == [False, True, False]


@pytest.mark.parametrize("fraction", [-0.1, 1.0, float("nan"), float("inf")])
def test_invalid_completion_reserve_fails_before_provider_call(fraction: float) -> None:
    with pytest.raises(ValueError, match="completion_budget_fraction"):
        run_supervisor("swali", completion_budget_fraction=fraction)


def test_run_passes_limits_and_returns_partial_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake(task: str, **kwargs: Any) -> SupervisorResult:
        seen.update(task=task, **kwargs)
        return SupervisorResult(answer_sw="Jibu lenye ushahidi", stop_reason="partial")

    monkeypatch.setattr(main, "run_supervisor", fake)
    assert main.run("swali", 12, 0.02, max_seconds=20) == "Jibu lenye ushahidi"
    assert seen == {
        "task": "swali",
        "max_iterations": 12,
        "max_budget_usd": 0.02,
        "max_seconds": 20,
    }


def test_chat_reuses_state_until_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    replies = iter(["follow-up", "/quit"])

    def fake(task: str, state: Any, **kwargs: Any) -> SupervisorResult:
        seen.append(len(state.history))
        state.history.append({"role": "user", "content": task})
        return SupervisorResult(answer_sw="Jibu", state=state)

    monkeypatch.setattr(main, "run_supervisor", fake)
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    main._chat("first", 8, 0.05)
    assert seen == [0, 1]


def test_low_memory_config_reaches_model_without_changing_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}

    class FakeModel:
        def __init__(self, name: str, **kwargs: Any) -> None:
            seen.update(name=name, **kwargs)

        def encode(self, texts: list[str], **kwargs: Any) -> Any:
            seen.update(texts=texts, **kwargs)
            return SimpleNamespace(tolist=lambda: [[1.0]])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel)
    )
    monkeypatch.setenv("DEVACCESS_EMBED_DEVICE", "cpu")
    monkeypatch.setenv("DEVACCESS_EMBED_BATCH_SIZE", "1")
    assert SentenceTransformerEmbedder().encode(["text"]) == [[1.0]]
    assert seen["name"] == "BAAI/bge-m3"
    assert seen["device"] == "cpu"
    assert seen["batch_size"] == 1
    assert seen["normalize_embeddings"] is True


def test_invalid_batch_size_fails_before_loading_model() -> None:
    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(batch_size=0)
