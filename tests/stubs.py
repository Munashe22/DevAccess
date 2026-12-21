"""Shared offline models, embedders and tool-result fixtures for agent tests."""

import json
from typing import Any

from devaccess.agents.data_agent import DataAgentResult
from devaccess.agents.evidence_agent import EvidenceAgentResult
from devaccess.agents.model import ModelReply


def tool_call_reply(
    name: str,
    arguments: dict[str, Any] | str,
    call_id: str = "c1",
    cost_usd: float = 0.001,
) -> ModelReply:
    """Build a scripted model reply that makes one tool call."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}
        ],
    }
    return ModelReply(
        message=message,
        prompt_tokens=100,
        completion_tokens=10,
        cost_usd=cost_usd,
        tool_calls=[{"id": call_id, "name": name, "arguments": raw}],
    )


def text_reply(
    content: str,
) -> ModelReply:
    """Build a scripted model reply with text and no tool call."""
    return ModelReply(
        message={"role": "assistant", "content": content},
        prompt_tokens=100,
        completion_tokens=10,
        cost_usd=0.001,
    )


class ScriptedClient:
    """Replays fixed replies, then a fallback reply forever, recording every prompt."""

    def __init__(
        self,
        replies: list[ModelReply],
        fallback: ModelReply | None = None,
    ) -> None:
        self._replies = list(replies)
        self._fallback = fallback or text_reply("still thinking")
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ModelReply:
        self.seen.append(list(messages))
        return self._replies.pop(0) if self._replies else self._fallback


class KeywordEmbedder:
    """Embeds text as counts of a few keywords, so similarity is predictable."""

    VOCAB: tuple[str, ...] = ("irrigation", "lessons", "school", "umwagiliaji", "m&e")

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [[float(t.lower().count(word)) for word in self.VOCAB] for t in texts]


class RecordingEmbedder(KeywordEmbedder):
    """A KeywordEmbedder that remembers the query of every encode call."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        self.queries.append(texts[0])
        return super().encode(texts)


DATA = {
    "series": "AG_PRD_FIESMS",
    "country": "Tanzania",
    "gap": False,
    "description": "food insecurity",
    "source": "UN SDG Global Database",
    "values": [{"year": 2024, "value": 57.0, "units": "PERCENT"}],
}


DOCUMENT = {
    "doc_id": "doc-1",
    "title": "Food security project",
    "date": "2020-01-01",
    "doc_type": "review",
    "abstract": "The outcome was moderately unsatisfactory.",
}


def plan_report(
    kinds: tuple[str, ...] = ("data",),
) -> dict[str, Any]:
    """Return a standalone food insecurity plan."""
    return {
        "request_en": "Food insecurity in Tanzania and project lessons",
        "tasks": [
            {"kind": kind, "request_en": f"Tanzania food insecurity {kind}"} for kind in kinds
        ],
        "place": "Tanzania",
        "domain": "agriculture",
        "topic": "food insecurity",
        "period": "latest",
        "interpretations": [],
        "clarification_sw": "",
        "out_of_scope": False,
    }


def data_worker(
    question: str,
    client: Any,
    **kwargs: Any,
) -> DataAgentResult:
    """Expose real-shaped tool messages to the shared client; not a free fake call."""
    client.complete([{"role": "tool", "name": "get_sdg_data", "content": json.dumps(DATA)}], [])
    return DataAgentResult(values=[{"value": 999}], answer_sw="UNTRUSTED WORKER DRAFT")


def evidence_worker(
    question: str,
    client: Any,
    **kwargs: Any,
) -> EvidenceAgentResult:
    """Return an abstract without pretending the worker's report is authoritative."""
    client.complete(
        [
            {
                "role": "tool",
                "name": "search_documents",
                "content": json.dumps({"documents": [DOCUMENT]}),
            }
        ],
        [],
    )
    return EvidenceAgentResult(evidence_missing=False)


class FlowClient:
    """Choose scripted reports by requested schema, recording real model invocations."""

    def __init__(
        self,
        kinds: tuple[str, ...] = ("data",),
        unsupported: bool = False,
        retry_tasks: list[dict[str, str]] | None = None,
    ) -> None:
        self.plan = plan_report(kinds)
        self.unsupported = unsupported
        self.retry_tasks = retry_tasks or []
        self.seen: list[tuple[list[dict[str, Any]], Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ModelReply:
        self.seen.append((messages, tools))
        if not tools:
            return ModelReply(message={"role": "assistant", "content": ""}, cost_usd=0.001)
        name = tools[0]["function"]["name"]
        payload = json.loads(messages[-1]["content"])
        if name == "report_query":
            return tool_call_reply(name, self.plan)
        if name == "report_draft":
            claims = [
                {
                    "claim_id": f"c-{i}",
                    "text_sw": "Dai lenye ushahidi.",
                    "evidence_ids": [e["evidence_id"]],
                    "ratings": {},
                    "calculations": (
                        [
                            {
                                "operation": "value",
                                "evidence_ids": [e["evidence_id"]],
                                "value": e["payload"]["value"],
                                "subject_id": e["evidence_id"],
                            }
                        ]
                        if e["kind"] == "data"
                        else []
                    ),
                }
                for i, e in enumerate(payload["evidence"])
            ]
            return tool_call_reply(name, {"claims": claims})
        checks = [
            {
                "claim_id": c["claim_id"],
                "status": "unsupported" if self.unsupported else "supported",
                "reason": "Source comparison",
            }
            for c in payload["claims"]
        ]
        return tool_call_reply(name, {"checks": checks, "retry_tasks": self.retry_tasks})
