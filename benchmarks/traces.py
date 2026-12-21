"""Record and reconcile cost observations for measured turns."""

from __future__ import annotations

import math
import os
import time
from typing import TYPE_CHECKING, Any

from dotenv import find_dotenv, load_dotenv

from devaccess.agents.model import LiteLLMClient, ModelReply

if TYPE_CHECKING:
    from langfuse import Langfuse


def _read_turn(
    tracer: Langfuse,
    output: dict[str, Any],
) -> dict[str, Any]:
    trace_id = output.get("langfuse_trace_id")
    if not trace_id:
        return {"verified": False, "reason": "missing trace ID"}
    page = tracer.api.observations.get_many(trace_id=trace_id, limit=100, fields="core,basic,usage")
    generations = [row for row in page.data if row.type == "GENERATION"]
    reported_usage = [row.usage_details or {} for row in generations]
    input_tokens = sum(row.get("input", 0) for row in reported_usage)
    output_tokens = sum(row.get("output", 0) for row in reported_usage)
    cost = sum((row.cost_details or {}).get("total", 0.0) for row in generations)
    root_found = any(
        row.name == "benchmark-turn" and not row.parent_observation_id for row in page.data
    )
    reconciled = (
        root_found
        and len(generations) == output["steps"]
        and input_tokens == output["prompt_tokens"]
        and output_tokens == output["completion_tokens"]
        and math.isclose(cost, output["estimated_cost_usd"], abs_tol=1e-9)
    )
    return {
        "verified": reconciled,
        "trace_id": trace_id,
        "root_found": root_found,
        "generations": len(generations),
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "estimated_cost_usd": cost,
    }


def load_tracer() -> Langfuse:
    """Load the optional SDK using the caller's Langfuse environment."""
    load_dotenv(find_dotenv(usecwd=True))
    if not all(os.getenv(key) for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
        raise ValueError("configure LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY for --langfuse")
    try:
        from langfuse import get_client
    except ImportError as exc:
        raise ValueError("install the project's tracing extra for --langfuse") from exc
    return get_client()


class TracedModelClient(LiteLLMClient):
    """Emit usage-only generations as children of the benchmark turn."""

    def __init__(
        self,
        model: str | None,
        tracer: Langfuse,
    ) -> None:
        super().__init__(model, max_rpm=0, sdk_retries=0)
        self._tracer = tracer

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        max_output_tokens: int | None = None,
    ) -> ModelReply:
        """Send one decision and record returned counts without prompt content."""
        attempts_before = self.provider_attempts
        retries_before = self.rate_limit_retries
        with self._tracer.start_as_current_observation(
            as_type="generation",
            name="model-decision",
            model=self.model,
        ) as generation:
            try:
                reply = super().complete(messages, tools, max_output_tokens=max_output_tokens)
            except Exception as exc:
                generation.update(level="ERROR", status_message=type(exc).__name__)
                raise
            else:
                generation.update(
                    usage_details={
                        "input": reply.prompt_tokens,
                        "output": reply.completion_tokens,
                    },
                    cost_details={"total": reply.cost_usd},
                )
                return reply
            finally:
                generation.update(
                    metadata={
                        "provider_attempts": self.provider_attempts - attempts_before,
                        "rate_limit_retries": self.rate_limit_retries - retries_before,
                    }
                )


def verify_traces(
    tracer: Langfuse,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read the exported observations and compare them to measured turn totals."""
    tracer.flush()
    pending = {row["id"]: row.get("output") or {} for row in records}
    details = {}
    deadline = time.monotonic() + 30
    while pending:
        for row_id, output in list(pending.items()):
            try:
                result = _read_turn(tracer, output)
            except Exception as exc:
                result = {"verified": False, "reason": type(exc).__name__}
            details[row_id] = result
            if result["verified"] or not output.get("langfuse_trace_id"):
                pending.pop(row_id)
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(1)
    return {
        "verified": bool(details) and all(row["verified"] for row in details.values()),
        "verified_turns": sum(row["verified"] for row in details.values()),
        "turns": details,
    }
