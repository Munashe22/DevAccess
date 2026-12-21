"""Typed hand-offs for query planning, evidence checking and conversation turns."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ConversationState:
    """Bounded context for one conversation; no evaluation labels belong here."""

    conversation_id: str
    place: str = ""
    domain: str = ""
    topic: str = ""
    period: str = ""
    history: list[dict[str, str]] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Subtask:
    """One independently actionable request to an existing worker."""

    kind: str
    request_en: str


@dataclass
class QueryPlan:
    """Standalone interpretation of the current question."""

    request_en: str
    tasks: list[Subtask]
    place: str
    domain: str
    topic: str
    period: str = ""
    interpretations: list[str] = field(default_factory=list)
    clarification_sw: str = ""
    out_of_scope: bool = False


@dataclass
class EvidenceRecord:
    """A tool-observed value, explicit gap, document abstract or passage."""

    evidence_id: str
    kind: str
    payload: dict[str, Any]


@dataclass
class Claim:
    """A Swahili claim and the evidence and ratings the verifier must check."""

    claim_id: str
    text_sw: str
    evidence_ids: list[str]
    ratings: dict[str, str] = field(default_factory=dict)
    calculations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VerificationResult:
    """Verdicts are keyed by claim ID; omitted claims never count as supported."""

    verdicts: dict[str, str] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    retry_tasks: list[Subtask] = field(default_factory=list)


@dataclass
class SupervisorResult:
    """JSON-friendly result consumed by the entry point and evaluation runner."""

    answer_sw: str = ""
    values: list[dict[str, Any]] = field(default_factory=list)
    passages: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    data_missing: bool = False
    evidence_missing: bool = False
    plan: QueryPlan | None = None
    claims: list[Claim] = field(default_factory=list)
    verification: VerificationResult = field(default_factory=VerificationResult)
    state: ConversationState | None = None
    # Run diagnostics are separate from the evidence supporting the answer.
    stop_reason: str = "reported"
    steps: int = 0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model_latency_s: float = 0.0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    configuration: dict[str, Any] = field(default_factory=dict)
    supporting_evidence: list[EvidenceRecord] = field(default_factory=list)

    def to_dict(
        self,
    ) -> dict[str, Any]:
        """Return serializable output without exposing provider configuration."""
        return asdict(self)
