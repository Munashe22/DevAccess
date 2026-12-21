"""Schema checks for evals/dataset/eval_set.jsonl.

The fields are documented in evals/dataset/README.md. `validate_row` returns a list of
problems so the loader and the tests can report all of them at once.
"""

from typing import Any

DOMAINS: frozenset[str] = frozenset(
    {"agriculture", "health", "education", "infrastructure", "poverty"}
)
COUNTRIES: frozenset[str] = frozenset({"Tanzania", "Kenya"})
SPLITS: frozenset[str] = frozenset({"validation", "test"})
EVIDENCE: frozenset[str] = frozenset({"data", "documents"})
MAX_TURNS: int = 3
MIN_TURNS: int = 2

_QUESTION_FIELDS: tuple[str, ...] = (
    "question_sw",
    "question_en",
    "evidence_needed",
    "expected_data",
    "expected_sources",
    "expected_facts",
    "expected_gap",
)


def _check_question(
    obj: dict[str, Any],
    where: str,
) -> list[str]:
    """Check the fields shared by single questions and conversation turns."""
    problems = [f"{where}: missing {key}" for key in _QUESTION_FIELDS if key not in obj]
    if problems:
        return problems
    if not obj["question_sw"].strip() or not obj["question_en"].strip():
        problems.append(f"{where}: empty question text")
    if not set(obj["evidence_needed"]) <= EVIDENCE or not obj["evidence_needed"]:
        problems.append(f"{where}: bad evidence_needed {obj['evidence_needed']}")
    if "data" in obj["evidence_needed"] and not obj["expected_data"]:
        problems.append(f"{where}: needs data but expected_data is empty")
    if "documents" in obj["evidence_needed"] and not obj["expected_sources"]:
        problems.append(f"{where}: needs documents but expected_sources is empty")
    return problems


def validate_row(
    row: dict[str, Any],
) -> list[str]:
    """Return every problem found in one eval row (empty list means valid).

    Args:
        row: One parsed line of the eval set.

    Returns:
        Human-readable problems, each prefixed with the row id.
    """
    rid = row.get("id", "<no id>")
    problems = [
        f"{rid}: missing {key}"
        for key in ("id", "type", "split", "domain", "country", "status")
        if key not in row
    ]
    if problems:
        return problems
    if row["domain"] not in DOMAINS:
        problems.append(f"{rid}: bad domain {row['domain']}")
    if row["country"] not in COUNTRIES:
        problems.append(f"{rid}: bad country {row['country']}")
    if row["split"] not in SPLITS:
        problems.append(f"{rid}: bad split {row['split']}")
    if row["type"] == "single":
        return problems + _check_question(row, rid)
    if row["type"] != "conversation":
        return problems + [f"{rid}: bad type {row['type']}"]
    turns = row.get("turns", [])
    if not MIN_TURNS <= len(turns) <= MAX_TURNS:
        problems.append(f"{rid}: {len(turns)} turns, expected {MIN_TURNS} to {MAX_TURNS}")
    for index, turn in enumerate(turns, start=1):
        where = f"{rid} turn {index}"
        problems += _check_question(turn, where)
        for key in ("rewritten_en", "state"):
            if key not in turn:
                problems.append(f"{where}: missing {key}")
    return problems
