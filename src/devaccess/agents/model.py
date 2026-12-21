"""Model client: one place that calls the language model and prices the call.

Every agent calls the model through ModelClient, so the model can be changed by
configuration (DEVACCESS_MODEL) and replaced by a stub in tests.
"""

import json
import logging
import math
import os
import re
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol

from devaccess.turn_runtime import TurnTimeout, remaining_timeout

logger = logging.getLogger(__name__)

DEFAULT_MODEL: str = "gemini/gemini-3.1-flash-lite"
REQUEST_TIMEOUT_S: float = 60.0
RETRIES: int = 1
# Gemini's free tier allows 15 requests per minute per model. Stay under it by default;
# set DEVACCESS_MAX_RPM higher on a paid key, or 0 to turn pacing off.
DEFAULT_MAX_RPM: int = 12
RATE_LIMIT_RETRIES: int = 3
DEFAULT_RETRY_WAIT_S: float = 30.0
MAX_RETRY_WAIT_S: float = 90.0
_RETRY_DELAY_PATTERN: re.Pattern[str] = re.compile(r"retry in ([\d.]+)s", re.IGNORECASE)


def _draft_json_request(
    messages: list[dict[str, Any]],
    tool: dict[str, Any],
) -> dict[str, Any]:
    # Gemini's function mode rejects parts of the draft schema. JSON mode supplies
    # the transport, and the caller validates the returned object against that schema.
    schema = json.dumps(tool["function"]["parameters"], ensure_ascii=False, separators=(",", ":"))
    instruction = (
        "Return the report_draft arguments as a single JSON object. "
        "Follow this JSON schema exactly: " + schema
    )
    return {
        "messages": [*messages, {"role": "user", "content": instruction}],
        "response_format": {"type": "json_object"},
    }


@dataclass
class ModelReply:
    """One model response in OpenAI chat format, with its token counts and cost."""

    message: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    provider_latency_s: float | None = None
    finish_reason: str | None = None


class ModelClient(Protocol):
    """Anything that can answer a chat turn with optional tools."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ModelReply:
        """Return the model's next message."""
        ...


class _Pacer:
    """Spaces calls so a process stays under a requests-per-minute limit."""

    def __init__(
        self,
        max_rpm: int,
    ) -> None:
        self._interval = 60.0 / max_rpm if max_rpm > 0 else 0.0
        self._next_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next call is allowed."""
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_at - now)
            if remaining_timeout(delay) < delay:
                raise TurnTimeout("turn deadline reached while pacing model calls")
            self._next_at = max(now, self._next_at) + self._interval
        if delay:
            time.sleep(delay)


_PACERS: dict[tuple[str, int], _Pacer] = {}


def _retry_wait(
    error: Exception,
) -> float:
    """Read the wait the provider asked for from a rate-limit error, within bounds."""
    match = _RETRY_DELAY_PATTERN.search(str(error))
    wait = float(match.group(1)) + 1.0 if match else DEFAULT_RETRY_WAIT_S
    return min(wait, MAX_RETRY_WAIT_S)


def price(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_token: float,
    output_usd_per_token: float,
) -> float:
    """Estimate call cost using explicitly supplied model-specific per-token rates."""
    return prompt_tokens * input_usd_per_token + completion_tokens * output_usd_per_token


class LiteLLMClient:
    """Calls a model through LiteLLM. The model comes from DEVACCESS_MODEL."""

    provider_attempts: int = 0
    rate_limit_retries: int = 0
    usage_reports: int = 0
    sdk_retries: int = RETRIES

    def __init__(
        self,
        model: str | None = None,
        *,
        max_rpm: int | None = None,
        sdk_retries: int = RETRIES,
    ) -> None:
        # Imported here: litellm takes several seconds to import, and tests and --help
        # should not pay for it.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))
        self._litellm = litellm
        self.model = model or os.getenv("DEVACCESS_MODEL", DEFAULT_MODEL)
        self.reasoning_effort = os.getenv("DEVACCESS_REASONING_EFFORT")
        self.sdk_retries = sdk_retries
        if max_rpm is None:
            max_rpm = int(os.getenv("DEVACCESS_MAX_RPM", DEFAULT_MAX_RPM))
        # Keep pacing across turns, not just within one worker or conversation turn.
        self._pacer = _PACERS.setdefault((self.model, max_rpm), _Pacer(max_rpm))
        self._input_rate, self._output_rate = self._rates()

    def _rates(
        self,
    ) -> tuple[float, float]:
        """Resolve model-specific estimates before spending money on an API call."""
        input_override = os.getenv("DEVACCESS_INPUT_USD_PER_M")
        output_override = os.getenv("DEVACCESS_OUTPUT_USD_PER_M")
        if bool(input_override) != bool(output_override):
            raise ValueError("set both input and output price overrides")
        if input_override and output_override:
            rates = float(input_override) / 1_000_000, float(output_override) / 1_000_000
        else:
            info = self._litellm.get_model_info(self.model)
            rates = info["input_cost_per_token"], info["output_cost_per_token"]
        if any(r is None or not math.isfinite(r) or r < 0 for r in rates):
            raise ValueError("unknown model prices; configure explicit price overrides")
        return rates

    def _completion_with_backoff(
        self,
        kwargs: dict[str, Any],
    ) -> Any:
        """Call the model, pacing requests and waiting out rate-limit errors."""
        self._last_provider_latency_s = 0.0
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            self._pacer.wait()
            timeout = remaining_timeout(kwargs.get("timeout", REQUEST_TIMEOUT_S))
            request = {**kwargs, "timeout": timeout}
            self.provider_attempts += 1
            self.rate_limit_retries += int(attempt > 0)
            try:
                started = time.perf_counter()
                try:
                    return self._litellm.completion(**request)
                finally:
                    self._last_provider_latency_s += time.perf_counter() - started
            except self._litellm.RateLimitError as exc:
                if attempt == RATE_LIMIT_RETRIES:
                    raise
                wait = _retry_wait(exc)
                if remaining_timeout(wait) < wait:
                    raise TurnTimeout("turn deadline reached while waiting to retry") from exc
                logger.warning(f"rate limited; waiting {wait:.0f}s (retry {attempt + 1})")
                time.sleep(wait)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        max_output_tokens: int | None = None,
    ) -> ModelReply:
        """Send the conversation to the model and return its reply.

        Args:
            messages: Chat messages so far.
            tools: Tool schemas the model may call, or None.
            max_output_tokens: Optional provider cap on completion tokens.

        Returns:
            The reply with token counts and an estimated cost.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": REQUEST_TIMEOUT_S,
            "num_retries": self.sdk_retries,
        }
        if max_output_tokens is not None:
            kwargs["max_tokens"] = max_output_tokens
        model_name = self.model.rsplit("/", 1)[-1]
        # OpenAI reasoning families reject temperature=0 at their default effort.
        if not model_name.startswith(("gpt-5", "o1", "o3", "o4")):
            kwargs["temperature"] = 0.0
        draft_json = bool(
            tools
            and len(tools) == 1
            and self.model.startswith("gemini/")
            and tools[0]["function"]["name"] == "report_draft"
        )
        if draft_json and tools:
            kwargs.update(_draft_json_request(messages, tools[0]))
        elif tools:
            # Provider adapters can rewrite nested schemas in place.
            kwargs["tools"] = deepcopy(tools)
            if len(tools) == 1:
                name = tools[0]["function"]["name"]
                is_openai = self.model.startswith("openai/")
                if is_openai or self.model.startswith("gemini/"):
                    kwargs["tool_choice"] = {"type": "function", "function": {"name": name}}
                if is_openai:
                    kwargs["parallel_tool_calls"] = False
        if getattr(self, "reasoning_effort", None):
            kwargs["reasoning_effort"] = self.reasoning_effort
        verification_effort = os.getenv("DEVACCESS_VERIFICATION_REASONING_EFFORT")
        if (
            tools
            and len(tools) == 1
            and tools[0]["function"]["name"] == "report_verification"
            and verification_effort
        ):
            kwargs["reasoning_effort"] = verification_effort
        response = self._completion_with_backoff(kwargs)
        message = response.choices[0].message
        usage = response.usage
        calls = [
            {"id": call.id, "name": call.function.name, "arguments": call.function.arguments}
            for call in (message.tool_calls or [])
        ]
        if draft_json and not calls and message.content:
            calls = [{"id": "draft-json", "name": "report_draft", "arguments": message.content}]
        reply = ModelReply(
            message=message.model_dump(exclude_none=True),
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=price(
                usage.prompt_tokens, usage.completion_tokens, self._input_rate, self._output_rate
            ),
            tool_calls=calls,
            provider_latency_s=self._last_provider_latency_s,
            finish_reason=getattr(response.choices[0], "finish_reason", None),
        )
        self.usage_reports += 1
        return reply
