"""Tests for the shared tool-calling loop. Offline: the model is scripted."""

import json
from typing import Any

import pytest

from devaccess.agents.loop import LoopSpec, run_loop
from devaccess.tools.registry import tool_schema
from tests.stubs import ScriptedClient, text_reply, tool_call_reply


def echo(text: str) -> dict[str, Any]:
    """Echo text back.

    Args:
        text: Anything.
    """
    return {"echo": text}


FINISH: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
}


def _spec() -> LoopSpec:
    return LoopSpec("You are a test agent.", {"echo": echo}, [tool_schema(echo)], FINISH)


def test_finish_tool_ends_the_run_with_its_arguments():
    client = ScriptedClient([tool_call_reply("finish", {"answer": "ok"})])
    outcome = run_loop(_spec(), "hi", client, max_iterations=4, max_budget_usd=1.0)
    assert outcome.stop_reason == "reported"
    assert outcome.report == {"answer": "ok"}
    assert outcome.steps == 1


def test_tool_result_reaches_the_model_before_finish():
    client = ScriptedClient(
        [
            tool_call_reply("echo", {"text": "habari"}),
            tool_call_reply("finish", {"answer": "ok"}, "c2"),
        ]
    )
    outcome = run_loop(_spec(), "hi", client, max_iterations=4, max_budget_usd=1.0)
    assert [t["name"] for t in outcome.tool_trace] == ["echo"]
    tool_messages = [m for m in client.seen[1] if m["role"] == "tool"]
    assert json.loads(tool_messages[0]["content"]) == {"echo": "habari"}


def test_step_ceiling_stops_a_model_that_never_finishes():
    client = ScriptedClient([], fallback=text_reply("still thinking"))
    outcome = run_loop(_spec(), "hi", client, max_iterations=3, max_budget_usd=1.0)
    assert outcome.stop_reason == "step_limit"
    assert outcome.steps == 3
    assert outcome.report is None


def test_budget_ceiling_stops_the_run():
    client = ScriptedClient([], fallback=tool_call_reply("echo", {"text": "x"}, cost_usd=0.02))
    outcome = run_loop(_spec(), "hi", client, max_iterations=10, max_budget_usd=0.03)
    assert outcome.stop_reason == "budget"
    assert outcome.steps == 2


def test_unknown_tool_is_reported_to_the_model_not_raised():
    client = ScriptedClient(
        [tool_call_reply("nope", {}), tool_call_reply("finish", {"answer": "ok"}, "c2")]
    )
    outcome = run_loop(_spec(), "hi", client, max_iterations=4, max_budget_usd=1.0)
    assert outcome.tool_trace[0]["error"].startswith("unknown tool")
    assert outcome.stop_reason == "reported"


@pytest.mark.parametrize(("iterations", "budget"), [(0, 1.0), (3, 0.0)])
def test_invalid_ceilings_are_rejected(iterations: int, budget: float):
    with pytest.raises(ValueError):
        run_loop(_spec(), "hi", ScriptedClient([]), iterations, budget)


def boom(text: str) -> dict[str, Any]:
    """Always fails.

    Args:
        text: Anything.
    """
    raise RuntimeError("disk on fire")


def test_a_tool_that_raises_is_reported_to_the_model_and_the_run_continues():
    spec = LoopSpec("You are a test agent.", {"boom": boom}, [tool_schema(boom)], FINISH)
    client = ScriptedClient(
        [tool_call_reply("boom", {"text": "x"}), tool_call_reply("finish", {"answer": "ok"})]
    )
    outcome = run_loop(spec, "hi", client, max_iterations=4, max_budget_usd=1.0)
    assert outcome.stop_reason == "reported"
    assert "boom failed" in outcome.tool_trace[0]["error"]
    assert "disk on fire" in outcome.tool_trace[0]["error"]
