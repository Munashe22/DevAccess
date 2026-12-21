"""A tool-calling loop for agents: a model node, a tools node and two hard ceilings.

The loop is a LangGraph graph. The model node calls the model and stops the run at the
step or budget ceiling; the tools node runs the requested tools and appends their
results. The run ends when the model calls the agent's finish tool.

The Data Agent keeps its own copy of this loop in data_agent.py. Moving it onto this
module is a separate change for its owner.
"""

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from jsonschema import ValidationError, validate
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from devaccess.agents.model import ModelClient, ModelReply
from devaccess.tools.registry import call_tool
from devaccess.turn_runtime import TurnTimeout, remaining_timeout

logger = logging.getLogger(__name__)


RECURSION_PER_STEP: int = 4


RECURSION_SLACK: int = 10


ToolFn = Callable[..., dict[str, Any]]


def _parse_report(
    reply: ModelReply,
    schema: dict[str, Any],
) -> dict[str, Any]:
    calls = reply.tool_calls
    if len(calls) != 1 or calls[0]["name"] != schema["function"]["name"]:
        raise InvalidReport("expected exactly one finish tool call")
    try:
        raw = calls[0]["arguments"]
        report = json.loads(raw) if isinstance(raw, str) else raw
        validate(report, schema["function"]["parameters"])
    except ValidationError as exc:
        raise InvalidReport(
            f"schema violation at {list(exc.absolute_path)}: {exc.validator}"
        ) from exc
    except (ValueError, TypeError) as exc:
        raise InvalidReport("finish arguments do not match the schema") from exc
    return report


def _parse_arguments(
    raw: str | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Parse tool-call arguments, returning None when they are not a JSON object."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class LoopState(TypedDict):
    """State carried through the graph."""

    messages: list[dict[str, Any]]
    steps: int
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    tool_trace: list[dict[str, Any]]
    report: dict[str, Any] | None
    stop_reason: str | None


@dataclass(frozen=True)
class LoopSpec:
    """What one agent brings to the loop: its prompt, its tools and its finish tool."""

    system_prompt: str
    tools: dict[str, ToolFn]
    tool_schemas: list[dict[str, Any]]
    finish_schema: dict[str, Any]

    @property
    def finish_name(self) -> str:
        """Name of the tool that ends the run."""
        return self.finish_schema["function"]["name"]


@dataclass(frozen=True)
class LoopOutcome:
    """What one run of the loop produced."""

    report: dict[str, Any] | None
    stop_reason: str
    steps: int
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def _make_model_node(
    spec: LoopSpec,
    client: ModelClient,
    max_iterations: int,
    max_budget_usd: float,
) -> Callable[[LoopState], dict[str, Any]]:
    """Build the node that calls the model, enforcing both ceilings."""
    schemas = spec.tool_schemas + [spec.finish_schema]

    def model_node(state: LoopState) -> dict[str, Any]:
        if state["steps"] >= max_iterations:
            return {"stop_reason": "step_limit"}
        if state["cost_usd"] >= max_budget_usd:
            return {"stop_reason": "budget"}
        messages = list(state["messages"])
        if state["steps"] == max_iterations - 1 and state["steps"] > 0:
            last_call = f"Last step. Call {spec.finish_name} now with what you have."
            messages.append({"role": "user", "content": last_call})
        reply = client.complete(messages, schemas)
        messages.append(reply.message)
        update: dict[str, Any] = {
            "messages": messages,
            "steps": state["steps"] + 1,
            "cost_usd": state["cost_usd"] + reply.cost_usd,
            "prompt_tokens": state["prompt_tokens"] + reply.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + reply.completion_tokens,
        }
        for call in reply.tool_calls:
            args = _parse_arguments(call["arguments"])
            if call["name"] == spec.finish_name and args is not None:
                update["report"] = args
                return update
        if not reply.tool_calls:
            nudge = f"Call {spec.finish_name} with your answer."
            messages.append({"role": "user", "content": nudge})
        return update

    return model_node


def _run_tool(
    name: str,
    args: dict[str, Any] | None,
    tools: dict[str, ToolFn],
) -> dict[str, Any]:
    """Run one tool call, turning any failure into an error result for the model."""
    if args is None:
        return {"error": "arguments were not a JSON object"}
    try:
        remaining_timeout(math.inf)
        return call_tool(name, args, tools)
    except TurnTimeout:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception(f"tool {name} raised")
        return {"error": f"{name} failed: {exc}"}


def _make_tools_node(
    tools: dict[str, ToolFn],
    client: ModelClient | None = None,
) -> Callable[[LoopState], dict[str, Any]]:
    """Build the node that runs the tool calls in the last assistant message."""

    def tools_node(state: LoopState) -> dict[str, Any]:
        messages = list(state["messages"])
        trace = list(state["tool_trace"])
        for call in messages[-1].get("tool_calls") or []:
            name = call["function"]["name"]
            args = _parse_arguments(call["function"]["arguments"])
            result = _run_tool(name, args, tools)
            trace.append({"name": name, "arguments": args, "error": result.get("error")})
            logger.info(f"tool {name} {args} -> {'error' if 'error' in result else 'ok'}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            # Last-step tool replies must survive even without another model call.
            observer = getattr(client, "observe_tool_results", None)
            if callable(observer):
                observer([messages[-1]])
        return {"messages": messages, "tool_trace": trace}

    return tools_node


def _route(
    state: LoopState,
) -> str:
    """Decide the next node after the model: finish, run tools, or ask again."""
    if state["stop_reason"] or state["report"] is not None:
        return END
    return "tools" if state["messages"][-1].get("tool_calls") else "model"


def _build_graph(
    spec: LoopSpec,
    client: ModelClient,
    max_iterations: int,
    max_budget_usd: float,
) -> CompiledStateGraph:
    """Assemble and compile the two-node graph."""
    graph = StateGraph(LoopState)
    graph.add_node("model", _make_model_node(spec, client, max_iterations, max_budget_usd))
    graph.add_node("tools", _make_tools_node(spec.tools, client))
    graph.set_entry_point("model")
    graph.add_conditional_edges("model", _route, {"tools": "tools", "model": "model", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def run_loop(
    spec: LoopSpec,
    user_content: str,
    client: ModelClient,
    max_iterations: int,
    max_budget_usd: float,
) -> LoopOutcome:
    """Run one agent until it calls its finish tool or hits a ceiling.

    Args:
        spec: The agent's prompt, tools and finish tool.
        user_content: The first user message.
        client: Model client.
        max_iterations: Hard ceiling on model calls. Must be at least 1.
        max_budget_usd: Stop once estimated spend reaches this. Must be positive.

    Returns:
        The finish tool's arguments (or None), why the run stopped, and its cost.

    Raises:
        ValueError: If a ceiling is out of range.
    """
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be at least 1, got {max_iterations}")
    if max_budget_usd <= 0:
        raise ValueError(f"max_budget_usd must be positive, got {max_budget_usd}")
    started = time.time()
    graph = _build_graph(spec, client, max_iterations, max_budget_usd)
    initial: LoopState = {
        "messages": [
            {"role": "system", "content": spec.system_prompt},
            {"role": "user", "content": user_content},
        ],
        "steps": 0,
        "cost_usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tool_trace": [],
        "report": None,
        "stop_reason": None,
    }
    limit = RECURSION_PER_STEP * max_iterations + RECURSION_SLACK
    final = graph.invoke(initial, config={"recursion_limit": limit})
    reported = final["report"] is not None
    return LoopOutcome(
        report=final["report"],
        stop_reason="reported" if reported else (final["stop_reason"] or "no_report"),
        steps=final["steps"],
        cost_usd=round(final["cost_usd"], 6),
        prompt_tokens=final["prompt_tokens"],
        completion_tokens=final["completion_tokens"],
        latency_s=round(time.time() - started, 3),
        tool_trace=final["tool_trace"],
    )


class LimitReached(RuntimeError):
    """The next model call would exceed a shared step or spend ceiling."""


class InvalidReport(ValueError):
    """The model did not return exactly one schema-valid finish report."""


def finish_schema(
    name: str,
    properties: dict[str, Any],
) -> dict[str, Any]:
    """Build a required-fields-only finish tool schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Return the structured decision. Call once, with no other tool calls.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def decide(
    prompt: str,
    payload: dict[str, Any],
    schema: dict[str, Any],
    client: ModelClient,
    max_attempts: int = 2,
    report_validator: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Request and validate one decision; malformed reports fail closed.

    Args:
        prompt: Agent instructions.
        payload: User context and public evidence, without evaluation labels.
        schema: Finish tool schema.
        client: Model client, normally the Supervisor's shared metered client.
        max_attempts: Bounded report attempts, all charged to the same shared client.
        report_validator: Optional semantic shape check raising InvalidReport.

    Returns:
        Schema-validated arguments of the single finish call.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    for attempt in range(max_attempts):
        reply = client.complete(messages, [schema])
        try:
            report = _parse_report(reply, schema)
            if report_validator:
                report_validator(report)
            return report
        except InvalidReport as exc:
            if attempt == max_attempts - 1:
                raise
            # Start a fresh request with feedback, without dangling assistant tool calls.
            messages = messages[:2] + [
                {
                    "role": "user",
                    "content": (
                        f"Your finish report was invalid: {exc}. Return exactly one call to "
                        f"{schema['function']['name']}, matching its schema and supplied IDs."
                    ),
                }
            ]
    raise InvalidReport("no finish report")


@dataclass
class MeteredClient:
    """Count every model invocation across all nodes, including failed attempts."""

    client: ModelClient
    max_iterations: int
    max_budget_usd: float
    steps: int = 0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_latency_s: float = 0.0
    tool_results: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(
        self,
    ) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not math.isfinite(self.max_budget_usd) or self.max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be finite and positive")

    def observe_tool_results(
        self,
        messages: list[dict[str, Any]],
    ) -> None:
        """Capture actual tool replies without requiring another model invocation."""
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                body = json.loads(message["content"])
            except (ValueError, TypeError):
                continue
            item = {"name": message.get("name"), "result": body}
            if isinstance(body, dict) and item not in self.tool_results:
                self.tool_results.append(item)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ModelReply:
        """Observe tool replies and enforce limits before calling the provider."""
        self.observe_tool_results(messages)
        remaining_timeout(math.inf)
        if self.steps >= self.max_iterations:
            raise LimitReached("step_limit")
        if self.cost_usd >= self.max_budget_usd:
            raise LimitReached("budget")
        # Failed provider attempts also consume a step, so errors cannot reset the cap.
        self.steps += 1
        started = time.perf_counter()
        try:
            reply = self.client.complete(messages, tools)
        except Exception:
            self.model_latency_s += time.perf_counter() - started
            raise
        measured = reply.provider_latency_s
        self.model_latency_s += measured if measured is not None else time.perf_counter() - started
        self.cost_usd += reply.cost_usd
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        return reply
