"""Compose unchanged worker scorers; context matching is a strict lexical proxy.

These checks do not independently establish final-answer fluency or semantic support.
The system's verifier verdicts are diagnostics, not an independent evaluation judge.
"""

import re
from typing import Any

from evals.data_scoring import score_data_row
from evals.evidence_scoring import score_evidence_row


def _tokens(
    text: str,
) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {"and", "the"}


def score_system_row(
    row: dict[str, Any],
    output: dict[str, Any],
) -> dict[str, Any]:
    """Score requested evidence only and, on conversations, resolved context.

    Args:
        row: Reference row or conversation turn. Never passed into the application.
        output: JSON-friendly Supervisor result.

    Returns:
        All required worker checks must pass. Context uses exact token sets, ignoring
        word order, case, punctuation and 'and/the'; synonyms can cause false failures.
        This is a context proxy, not a semantic score of rewritten_en.
    """
    parts: list[dict[str, Any]] = []
    if "data" in row["evidence_needed"]:
        parts.append(score_data_row(row, output["values"], output["data_missing"]))
    if "documents" in row["evidence_needed"]:
        parts.append(score_evidence_row(row, output["sources"], output["passages"]))
    score = {key: value for part in parts for key, value in part.items() if key != "correct"}
    score["context_ok"] = None
    if "state" in row:
        plan = output.get("plan") or {}
        score["context_ok"] = all(
            _tokens(str(plan.get(key, ""))) == _tokens(str(row["state"][key]))
            for key in ("place", "domain", "topic")
        )
    checks = [p["correct"] for p in parts]
    if score["context_ok"] is not None:
        checks.append(score["context_ok"])
    # Infrastructure failures and empty answers must never become successful rows.
    score["correct"] = (
        bool(parts)
        and all(checks)
        and bool(output.get("answer_sw"))
        and output.get("stop_reason") not in {"error", "clarification", "out_of_scope"}
    )
    return score
