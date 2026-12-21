"""Query planning, structured reports and shared model accounting. Offline."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from devaccess.agents import model as model_module
from devaccess.agents.contracts import ConversationState
from devaccess.agents.loop import InvalidReport, LimitReached, MeteredClient, decide, finish_schema
from devaccess.agents.model import LiteLLMClient, ModelReply
from devaccess.agents.query_agent import run_query_agent
from tests.stubs import ScriptedClient, plan_report, text_reply, tool_call_reply


@pytest.mark.parametrize("kinds", [("data",), ("documents",), ("data", "documents")])
def test_query_returns_typed_tasks(kinds: tuple[str, ...]) -> None:
    client = ScriptedClient([tool_call_reply("report_query", plan_report(kinds))])
    result = run_query_agent("swali", ConversationState("a"), client)
    assert tuple(t.kind for t in result.tasks) == kinds


def test_query_rejects_an_object_as_the_task_kind() -> None:
    malformed = plan_report()
    malformed["tasks"][0]["kind"] = {}
    client = ScriptedClient(
        [tool_call_reply("report_query", malformed), tool_call_reply("report_query", plan_report())]
    )
    result = run_query_agent("swali", ConversationState("a"), client)
    assert result.tasks[0].kind == "data"
    assert len(client.seen) == 2


def test_follow_up_receives_history_but_no_reference_fields() -> None:
    state = ConversationState(
        "a",
        topic="food insecurity",
        place="Tanzania",
        history=[{"role": "user", "content": "food question"}],
    )
    report = plan_report()
    report.update(place="Kenya and Tanzania", request_en="Compare food insecurity")
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent("Na Kenya?", state, client)
    payload = json.loads(client.seen[0][1]["content"])
    assert payload["context"]["topic"] == "food insecurity"
    assert payload["context"]["history"] == state.history
    assert result.place == "Kenya and Tanzania"
    assert set(payload) == {"question_sw", "context"}
    assert state.place == "Tanzania"


def test_comparison_scope_cannot_keep_only_the_old_country() -> None:
    report = plan_report()
    report.update(place="Kenya", request_en="Compare food insecurity in Kenya and Tanzania.")
    report["tasks"][0]["request_en"] = "Compare Kenya and Tanzania national food insecurity."
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent("Na Tanzania?", ConversationState("a", place="Kenya"), client)
    assert result.place == "Kenya and Tanzania"


def test_comparison_normalization_preserves_a_requested_region() -> None:
    report = plan_report()
    report.update(place="Dodoma", request_en="Rainfall in Dodoma, Tanzania, versus Kenya.")
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent("swali", ConversationState("a"), client)
    assert result.place == "Dodoma"


def test_comparison_follow_up_queries_both_countries() -> None:
    report = plan_report()
    report.update(place="Tanzania", request_en="Food insecurity in Tanzania")
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent(
        "Na Tanzania ikoje ikilinganishwa?",
        ConversationState("a", place="Kenya", topic="food insecurity"),
        client,
    )
    assert result.place == "Kenya and Tanzania"
    assert all(country in result.tasks[0].request_en for country in ("Kenya", "Tanzania"))


def test_comparison_keeps_an_explicit_change_of_topic() -> None:
    report = plan_report()
    report.update(
        topic="primary completion rate", place="Tanzania", request_en="Tanzania education"
    )
    report["tasks"][0]["request_en"] = "Tanzania primary completion rate"
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent(
        "Na kiwango cha kumaliza shule Tanzania ikilinganishwa?",
        ConversationState("a", place="Kenya", topic="food insecurity"),
        client,
    )
    assert "food insecurity" not in result.tasks[0].request_en
    assert "primary completion rate" in result.tasks[0].request_en


def test_contextual_project_lessons_search_needs_no_project_name() -> None:
    wrong = plan_report(("documents",))
    wrong["clarification_sw"] = "Unamaanisha mradi upi?"
    corrected = plan_report(("documents",))
    corrected["tasks"][0]["request_en"] = "Find Tanzania health project lessons learned."
    client = ScriptedClient(
        [
            tool_call_reply("report_query", wrong),
            tool_call_reply("report_query", corrected),
        ]
    )
    result = run_query_agent(
        "Tanzania ilijifunza nini kutokana na miradi yake kuhusu hili?",
        ConversationState("a", place="Tanzania", topic="maternal mortality ratio"),
        client,
    )
    assert not result.clarification_sw
    assert result.tasks[0].kind == "documents"


@pytest.mark.parametrize("kind", ["data", "documents"])
def test_comparison_with_empty_old_place_has_no_leading_conjunction(kind: str) -> None:
    report = plan_report((kind,))
    report.update(place="", request_en="Compare projects", topic="food insecurity")
    report["tasks"][0]["request_en"] = "Tanzania project results"
    client = ScriptedClient([tool_call_reply("report_query", report)])
    result = run_query_agent(
        "Linganisha Kenya na Tanzania.",
        ConversationState("a", topic="food insecurity"),
        client,
    )
    assert result.place == "Kenya and Tanzania"
    assert not result.place.startswith(" and ")
    assert all(c in result.tasks[0].request_en for c in ("Kenya", "Tanzania"))


def test_named_project_is_searched_before_optional_follow_up_questions() -> None:
    wrong = plan_report(("documents",))
    wrong["clarification_sw"] = "Unataka pia ripoti kamili?"
    client = ScriptedClient(
        [
            tool_call_reply("report_query", wrong),
            tool_call_reply("report_query", plan_report(("documents",))),
        ]
    )
    result = run_query_agent(
        'Mradi wa "Rural Water Project" nchini Tanzania ulifikia matokeo?',
        ConversationState("a"),
        client,
    )
    assert not result.clarification_sw
    assert result.tasks[0].kind == "documents"
    assert len(client.seen) == 2


def test_project_lessons_cannot_be_routed_as_training_activities() -> None:
    wrong = plan_report(("documents",))
    wrong["tasks"][0]["request_en"] = "List training participants for the project."
    corrected = plan_report(("documents",))
    corrected["tasks"][0]["request_en"] = "Find lessons learned from the project."
    client = ScriptedClient(
        [
            tool_call_reply("report_query", wrong),
            tool_call_reply("report_query", corrected),
        ]
    )
    result = run_query_agent(
        'Ni mafunzo gani ya mradi wa "Rural Water Project" nchini Tanzania?',
        ConversationState("a"),
        client,
    )
    assert "lessons" in result.tasks[0].request_en
    assert len(client.seen) == 2


@pytest.mark.parametrize(
    "field,value", [("clarification_sw", "Unamaanisha nini?"), ("out_of_scope", True)]
)
def test_clarification_and_scope_never_dispatch_workers(field: str, value: object) -> None:
    report = plan_report()
    report[field] = value
    client = ScriptedClient([tool_call_reply("report_query", report)])
    assert run_query_agent("swali", ConversationState("a"), client).tasks == []


@pytest.mark.parametrize(
    "reply",
    [
        text_reply("hello"),
        tool_call_reply("report_query", {"tasks": []}),
        tool_call_reply("report_query", "{bad json"),
    ],
)
def test_bad_model_reports_fail_closed(reply: object) -> None:
    with pytest.raises(InvalidReport):
        run_query_agent("swali", ConversationState("a"), ScriptedClient([reply]))


def test_new_topic_period_and_region_replace_old_context() -> None:
    report = plan_report()
    report.update(topic="rainfall", place="Dodoma", period="1991-2020")
    report["tasks"][0]["request_en"] = "Typical rainfall in Dodoma, 1991-2020"
    result = run_query_agent(
        "Mvua Dodoma?",
        ConversationState("a", topic="poverty"),
        ScriptedClient([tool_call_reply("report_query", report)]),
    )
    assert (result.topic, result.place, result.period) == ("rainfall", "Dodoma", "1991-2020")


def test_empty_question_is_rejected_without_model_call() -> None:
    client = ScriptedClient([])
    with pytest.raises(ValueError):
        run_query_agent(" ", ConversationState("a"), client)
    assert not client.seen


def _client() -> LiteLLMClient:
    client = LiteLLMClient.__new__(LiteLLMClient)
    client.model = "openai/example"
    client._litellm = SimpleNamespace(
        get_model_info=lambda model: {
            "input_cost_per_token": 0.000002,
            "output_cost_per_token": 0.000008,
        }
    )
    return client


def test_model_prices_are_not_gemini_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEVACCESS_INPUT_USD_PER_M", raising=False)
    monkeypatch.delenv("DEVACCESS_OUTPUT_USD_PER_M", raising=False)
    assert _client()._rates() == (0.000002, 0.000008)


def test_explicit_rates_require_both_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVACCESS_INPUT_USD_PER_M", "1")
    monkeypatch.delenv("DEVACCESS_OUTPUT_USD_PER_M", raising=False)
    with pytest.raises(ValueError):
        _client()._rates()
    monkeypatch.setenv("DEVACCESS_OUTPUT_USD_PER_M", "4")
    assert _client()._rates() == (0.000001, 0.000004)


def test_no_more_calls_after_one_call_overshoots_budget() -> None:
    reply = ModelReply(
        {"role": "assistant", "content": ""},
        cost_usd=0.02,
        prompt_tokens=100,
        completion_tokens=20,
        provider_latency_s=0.125,
    )
    client = ScriptedClient([reply])
    meter = MeteredClient(client, 8, 0.01)
    meter.complete([], None)
    with pytest.raises(LimitReached, match="budget"):
        meter.complete([], None)
    assert meter.steps == 1
    assert len(client.seen) == 1
    assert meter.cost_usd == 0.02
    assert meter.prompt_tokens == 100
    assert meter.model_latency_s == 0.125


def test_failed_provider_attempt_consumes_a_step() -> None:
    class Broken:
        def complete(self, *args: Any) -> ModelReply:
            raise TimeoutError("timeout")

    meter = MeteredClient(Broken(), 1, 0.01)
    with pytest.raises(TimeoutError):
        meter.complete([], None)
    with pytest.raises(LimitReached, match="step_limit"):
        meter.complete([], None)
    assert meter.steps == 1


def test_completion_records_model_specific_cost_and_provider_time() -> None:
    class Message:
        tool_calls = []

        def model_dump(self, **kwargs: Any) -> dict[str, Any]:
            return {"role": "assistant", "content": "answer"}

    client = _client()
    client._input_rate, client._output_rate = client._rates()
    client._last_provider_latency_s = 0.25
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=Message())],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
    )
    client._completion_with_backoff = lambda kwargs: response
    reply = client.complete([], None)
    assert reply.cost_usd == pytest.approx(0.0036)
    assert reply.provider_latency_s == 0.25


@pytest.mark.parametrize(
    "model,has_temperature", [("openai/gpt-5-mini", False), ("gemini/example", True)]
)
def test_reasoning_models_omit_unsupported_temperature(
    model: str,
    has_temperature: bool,
) -> None:
    client = _client()
    client.model = model
    client.reasoning_effort = "minimal"
    seen = {}

    def inspect_request(kwargs: dict[str, Any]) -> Any:
        seen.update(kwargs)
        raise TimeoutError("no provider call")

    client._completion_with_backoff = inspect_request
    with pytest.raises(TimeoutError):
        client.complete([], None)
    assert ("temperature" in seen) is has_temperature
    assert seen["reasoning_effort"] == "minimal"


def test_provider_latency_excludes_pacing_and_explicit_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    attempts = []

    class RateLimited(Exception):
        pass

    def advance(seconds: float) -> None:
        clock[0] += seconds

    def completion(**kwargs: Any) -> str:
        attempts.append(1)
        advance(3)
        if len(attempts) == 1:
            raise RateLimited("retry in 10s")
        return "response"

    client = _client()
    client._pacer = SimpleNamespace(wait=lambda: advance(100))
    client._litellm = SimpleNamespace(completion=completion, RateLimitError=RateLimited)
    monkeypatch.setattr(model_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(model_module.time, "sleep", advance)
    assert client._completion_with_backoff({}) == "response"
    assert clock[0] > 200
    assert client._last_provider_latency_s == 6
    assert client.provider_attempts == 2
    assert client.rate_limit_retries == 1


def test_invalid_finish_report_gets_one_metered_correction() -> None:
    client = ScriptedClient(
        [
            tool_call_reply("report_query", {"tasks": []}),
            tool_call_reply("report_query", plan_report()),
        ]
    )
    meter = MeteredClient(client, 3, 0.05)
    result = run_query_agent("swali", ConversationState("a"), meter)
    assert result.tasks[0].kind == "data"
    assert meter.steps == 2
    assert meter.cost_usd == pytest.approx(0.002)
    assert [m["role"] for m in client.seen[1]] == ["system", "user", "user"]


def test_correction_cannot_exceed_shared_step_limit() -> None:
    client = ScriptedClient([tool_call_reply("report_query", {})])
    meter = MeteredClient(client, 1, 0.05)
    with pytest.raises(LimitReached, match="step_limit"):
        run_query_agent("swali", ConversationState("a"), meter)
    assert meter.steps == 1
    assert len(client.seen) == 1


def test_openai_finish_call_is_forced_and_verifier_effort_is_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client.reasoning_effort = "minimal"
    monkeypatch.setenv("DEVACCESS_VERIFICATION_REASONING_EFFORT", "medium")
    seen = {}

    def inspect_request(kwargs: dict[str, Any]) -> Any:
        seen.update(kwargs)
        raise TimeoutError("no provider call")

    client._completion_with_backoff = inspect_request
    tools = [{"type": "function", "function": {"name": "report_verification"}}]
    with pytest.raises(TimeoutError):
        client.complete([], tools)
    assert seen["tool_choice"]["function"]["name"] == "report_verification"
    assert seen["parallel_tool_calls"] is False
    assert seen["reasoning_effort"] == "medium"


def test_openai_worker_keeps_freedom_to_choose_its_tool() -> None:
    client = _client()
    seen = {}

    def inspect_request(kwargs: dict[str, Any]) -> Any:
        seen.update(kwargs)
        raise TimeoutError("no provider call")

    client._completion_with_backoff = inspect_request
    tools = [
        {"type": "function", "function": {"name": name}}
        for name in ("get_sdg_data", "report_findings")
    ]
    with pytest.raises(TimeoutError):
        client.complete([], tools)
    assert "tool_choice" not in seen


def test_gemini_forces_the_query_finish_call() -> None:
    client = _client()
    client.model = "gemini/fixture"
    seen = {}

    def inspect_request(kwargs: dict[str, Any]) -> Any:
        seen.update(kwargs)
        raise TimeoutError("no provider call")

    client._completion_with_backoff = inspect_request
    tools = [{"type": "function", "function": {"name": "report_query"}}]
    with pytest.raises(TimeoutError):
        client.complete([], tools)
    assert seen["tool_choice"]["function"]["name"] == "report_query"
    assert "parallel_tool_calls" not in seen


def test_gemini_draft_json_uses_the_same_schema_and_one_metered_correction() -> None:
    client = _client()
    client.model = "gemini/fixture"
    client._input_rate = client._output_rate = 0.000001
    client._last_provider_latency_s = 0.01
    seen: list[dict[str, Any]] = []
    schema = finish_schema("report_draft", {"evidence_id": {"type": "string", "enum": ["given"]}})

    def complete(request: dict[str, Any]) -> Any:
        seen.append(request)
        content = json.dumps({"evidence_id": "other" if len(seen) == 1 else "given"})
        message = SimpleNamespace(
            content=content,
            tool_calls=None,
            model_dump=lambda **kwargs: {"role": "assistant", "content": content},
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=16, completion_tokens=8),
        )

    client._completion_with_backoff = complete
    meter = MeteredClient(client, 3, 0.05)
    assert decide("Draft", {}, schema, meter) == {"evidence_id": "given"}
    assert meter.steps == len(seen) == 2
    assert all(request["response_format"] == {"type": "json_object"} for request in seen)
    assert all("tools" not in request for request in seen)
    assert "schema violation at ['evidence_id']" in seen[1]["messages"][-2]["content"]


def test_provider_cannot_modify_the_schema_used_for_validation() -> None:
    client = _client()
    tool = {
        "type": "function",
        "function": {
            "name": "report_query",
            "parameters": {"type": "object", "properties": {"kind": {"type": "string"}}},
        },
    }

    def rewrite_schema(kwargs: dict[str, Any]) -> Any:
        kwargs["tools"][0]["function"]["parameters"]["properties"]["kind"].clear()
        raise TimeoutError("no provider call")

    client._completion_with_backoff = rewrite_schema
    with pytest.raises(TimeoutError):
        client.complete([], [tool])
    assert tool["function"]["parameters"]["properties"]["kind"] == {"type": "string"}
