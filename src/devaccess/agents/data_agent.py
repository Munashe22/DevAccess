"""The Data Agent: answers the numeric part of a question from live development data.

It reads a Swahili question about Tanzania or Kenya, chooses the place and indicator,
calls the data tools (UN SDG indicators and World Bank climate normals), and finishes by
calling report_findings with a Swahili answer and the exact values it used. The values
are returned as structured data so the eval can score them without reading prose.

The loop is a LangGraph graph with two nodes, model and tools. Both ceilings, the step
count and the dollar budget, are arguments because the harness and benchmarks set them.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from devaccess.agents.model import LiteLLMClient, ModelClient
from devaccess.tools.registry import DATA_TOOLS, call_tool, data_tool_schemas

logger = logging.getLogger(__name__)

MAX_ITERATIONS: int = 8
MAX_BUDGET_USD: float = 0.05
REPORT_TOOL: str = "report_findings"

SYSTEM_PROMPT: str = """You are the Data Agent for DevAccess. You answer the numeric part of \
questions about Tanzania and Kenya. Questions arrive in Swahili.

Rules:
1. Every number must come from a tool call. Never answer a number from memory.
2. Work out the place and the topic. Use search_sdg_series with English keywords to find \
the indicator, then get_sdg_data. For rainfall, seasons, dry or wet months, or heat, use \
get_climate_monthly. Use lookup_place when a place other than Tanzania or Kenya is named.
3. Use national totals unless the question names a group (an age band, an education \
level). If get_sdg_data returns ambiguous_dimensions, choose the group the question asks \
about and call it again with dimension_filters.
4. Report the latest year unless the question names a year. Always state the year.
5. If the data does not exist (gap is true, an unsupported place, no value for the year \
asked), say so plainly and set data_missing to true. Do not guess, do not use another \
country's or another year's figure as if it answered the question. You may mention a \
related indicator as a different indicator, clearly labelled, but never present it as the \
one asked for.
6. For a comparison, fetch both countries and say which is higher.
7. Be efficient: you have a small step budget.

Finish by calling report_findings exactly once. answer_sw is a short answer in Swahili \
that gives each value with its unit and year and names the source. values lists every \
number you relied on, one entry per value, copied exactly from the tool results (for \
climate, one entry per month you used, with month as "01" to "12"). If no value exists \
for what was asked, set data_missing to true and leave that value out of values."""

REPORT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REPORT_TOOL,
        "description": "Give the final answer and the exact values used. Call this once, last.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer_sw": {"type": "string", "description": "The answer in Swahili."},
                "data_missing": {
                    "type": "boolean",
                    "description": "True if some requested data does not exist.",
                },
                "values": {
                    "type": "array",
                    "description": "Every number relied on, copied from tool results.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string", "description": "sdg or cckp"},
                            "series": {"type": "string", "description": "SDG series code"},
                            "place_code": {
                                "type": "string",
                                "description": "Climate geography code, such as TZA",
                            },
                            "variable": {"type": "string", "description": "pr or tas"},
                            "country": {"type": "string"},
                            "year": {"type": "integer"},
                            "month": {"type": "string", "description": "01 to 12"},
                            "value": {"type": "number"},
                            "units": {"type": "string"},
                        },
                        "required": ["source", "country", "value"],
                    },
                },
            },
            "required": ["answer_sw", "data_missing", "values"],
        },
    },
}


class AgentState(TypedDict):
    """State carried through the graph."""

    messages: list[dict[str, Any]]
    steps: int
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    tool_trace: list[dict[str, Any]]
    report: dict[str, Any] | None
    stop_reason: str | None


@dataclass
class DataAgentResult:
    """What one run produced."""

    answer_sw: str = ""
    values: list[dict[str, Any]] = field(default_factory=list)
    data_missing: bool = False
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


def _make_model_node(
    client: ModelClient,
    max_iterations: int,
    max_budget_usd: float,
):
    """Build the node that calls the model, enforcing both ceilings."""
    schemas = data_tool_schemas() + [REPORT_SCHEMA]

    def model_node(state: AgentState) -> dict[str, Any]:
        if state["steps"] >= max_iterations:
            return {"stop_reason": "step_limit"}
        if state["cost_usd"] >= max_budget_usd:
            return {"stop_reason": "budget"}
        messages = list(state["messages"])
        if state["steps"] == max_iterations - 1 and state["steps"] > 0:
            messages.append(
                {
                    "role": "user",
                    "content": "Last step. Call report_findings now with what you have.",
                }
            )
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
            if call["name"] == REPORT_TOOL and args is not None:
                update["report"] = args
                return update
        if not reply.tool_calls:
            messages.append({"role": "user", "content": "Call report_findings with your answer."})
        return update

    return model_node


def _tools_node(
    state: AgentState,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Run the tool calls in the last assistant message and append their results."""
    messages = list(state["messages"])
    trace = list(state["tool_trace"])
    for call in messages[-1].get("tool_calls") or []:
        name = call["function"]["name"]
        args = _parse_arguments(call["function"]["arguments"])
        result = (
            call_tool(name, args, DATA_TOOLS)
            if args is not None
            else {"error": "arguments were not a JSON object"}
        )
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
        # Publish before the next model step can stop at its call or budget ceiling.
        observer = getattr(client, "observe_tool_results", None)
        if callable(observer):
            observer([messages[-1]])
    return {"messages": messages, "tool_trace": trace}


def _route(
    state: AgentState,
) -> str:
    """Decide the next node after the model: finish, run tools, or ask again."""
    if state["stop_reason"] or state["report"] is not None:
        return END
    last = state["messages"][-1]
    return "tools" if last.get("tool_calls") else "model"


def _build_graph(
    client: ModelClient,
    max_iterations: int,
    max_budget_usd: float,
):
    """Assemble and compile the two-node graph."""
    graph = StateGraph(AgentState)
    graph.add_node("model", _make_model_node(client, max_iterations, max_budget_usd))
    graph.add_node("tools", lambda state: _tools_node(state, client))
    graph.set_entry_point("model")
    graph.add_conditional_edges("model", _route, {"tools": "tools", "model": "model", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def run_data_agent(
    question: str,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    client: ModelClient | None = None,
) -> DataAgentResult:
    """Answer one question with the data tools.

    Args:
        question: The user's question, normally in Swahili.
        max_iterations: Hard ceiling on model calls.
        max_budget_usd: Stop once estimated spend reaches this.
        client: Model client. Defaults to LiteLLM with DEVACCESS_MODEL.

    Returns:
        The result, with the structured values, cost, steps and tool trace. When a
        ceiling stops the run before a report, stop_reason says which and the answer
        is empty.
    """
    started = time.time()
    graph = _build_graph(client or LiteLLMClient(), max_iterations, max_budget_usd)
    initial: AgentState = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "steps": 0,
        "cost_usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tool_trace": [],
        "report": None,
        "stop_reason": None,
    }
    final = graph.invoke(initial, config={"recursion_limit": 4 * max_iterations + 10})
    report = final["report"] or {}
    return DataAgentResult(
        answer_sw=report.get("answer_sw", ""),
        values=report.get("values") or [],
        data_missing=bool(report.get("data_missing", False)),
        stop_reason="reported" if final["report"] else (final["stop_reason"] or "no_report"),
        steps=final["steps"],
        cost_usd=round(final["cost_usd"], 6),
        prompt_tokens=final["prompt_tokens"],
        completion_tokens=final["completion_tokens"],
        latency_s=round(time.time() - started, 3),
        tool_trace=final["tool_trace"],
    )
