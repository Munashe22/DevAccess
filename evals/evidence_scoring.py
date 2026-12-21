"""Score an Evidence Agent report against the eval row's expected documents.

The scorer reads structured fields (document IDs, ratings, passage text), not the
Swahili answer, so a fluent wrong answer cannot pass. Whether the answer itself states
the facts needs the judge, not this file.

What each check shows when the system fails:
- source_ok: false when any expected document was neither cited nor read, even if the
  answer sounds right.
- source_precision: |expected & found| / |found|, None when nothing was found.
  Diagnostic only, not part of correct: it shows extra documents the subset test allows.
- rating_ok: false when the reported outcome rating differs from expected_ratings, for
  example a moderately unsatisfactory project called satisfactory. None on rows that
  do not ask for a rating.
- lesson_coverage: share of the expected documents' lesson sentences whose content
  words mostly appear in the retrieved passages. Diagnostic only, not part of correct:
  the lessons were parsed from abstracts, many are cut off mid-sentence, and the full
  text words the same lesson differently, so it is a lower bound.
rating_ok skips expected ratings that are null or off the scale, and otherwise needs the
document to be among the cited sources. This closes a false pass for uncited documents
whose expected rating did not normalise; it does not loosen the check.
A row is correct when source_ok holds and rating_ok is not false.

The rating scale is written here and in the agent separately on purpose: the scorer
must not share code with the system it scores.
"""

import re
from typing import Any

OUTCOME_RATINGS: frozenset[str] = frozenset(
    {
        "highly satisfactory",
        "satisfactory",
        "moderately satisfactory",
        "moderately unsatisfactory",
        "unsatisfactory",
        "highly unsatisfactory",
    }
)
LESSON_MIN_SHARE: float = 0.6
MIN_TOKEN_CHARS: int = 3
_TOKEN: re.Pattern[str] = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "was",
        "were",
        "are",
        "this",
        "from",
        "have",
        "has",
        "been",
        "its",
        "into",
        "their",
        "should",
        "which",
        "some",
        "included",
        "lessons",
        "learned",
        "lesson",
        "also",
        "not",
        "but",
    }
)


def normalize_rating(
    text: Any,
) -> str | None:
    """Lowercase a rating and turn hyphens and underscores into spaces.

    Args:
        text: A rating as written anywhere.

    Returns:
        The rating on the six-point scale, or None if it is not one.
    """
    cleaned = " ".join(re.sub(r"[-_]", " ", str(text or "").lower()).split())
    return cleaned if cleaned in OUTCOME_RATINGS else None


def _content_tokens(
    text: str,
) -> set[str]:
    return {
        t for t in _TOKEN.findall(text.lower()) if len(t) >= MIN_TOKEN_CHARS and t not in _STOPWORDS
    }


def _lesson_found(
    lesson: str,
    evidence_tokens: set[str],
) -> bool:
    tokens = _content_tokens(lesson)
    if not tokens:
        return False
    return len(tokens & evidence_tokens) / len(tokens) >= LESSON_MIN_SHARE


def _rating_ok(
    row: dict[str, Any],
    sources: list[dict[str, Any]],
) -> bool | None:
    if not row.get("asks_rating") or not row.get("expected_ratings"):
        return None
    expected = {
        str(e["doc_id"]): normalize_rating(e.get("rating")) for e in row["expected_ratings"]
    }
    expected = {doc_id: rating for doc_id, rating in expected.items() if rating is not None}
    if not expected:
        return None
    reported = {str(s.get("doc_id")): normalize_rating(s.get("rating")) for s in sources}
    return all(
        doc_id in reported and reported[doc_id] == rating for doc_id, rating in expected.items()
    )


def score_evidence_row(
    row: dict[str, Any],
    sources: list[dict[str, Any]],
    passages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score a structured evidence report against a row's expected documents.

    Args:
        row: An eval row with expected_sources, expected_ratings and asks_rating.
        sources: The documents the system cited, each with doc_id and rating.
        passages: The passages the system relied on, each with doc_id and text.

    Returns:
        A dict with correct, source_ok, rating_ok (None when not asked),
        source_precision (diagnostic, None when nothing found),
        lesson_coverage (None when the row has no lessons), lessons_found, lessons_total.
    """
    expected_ids = {str(s["id"]) for s in row["expected_sources"]}
    found_ids = {str(s.get("doc_id")) for s in sources} | {str(p.get("doc_id")) for p in passages}
    source_ok = bool(expected_ids) and expected_ids <= found_ids
    rating_ok = _rating_ok(row, sources)
    precision = len(expected_ids & found_ids) / len(found_ids) if found_ids else None
    lessons = [lesson for s in row["expected_sources"] for lesson in s.get("lessons", [])]
    evidence_tokens = _content_tokens(" ".join(str(p.get("text", "")) for p in passages))
    found = sum(_lesson_found(lesson, evidence_tokens) for lesson in lessons)
    return {
        "correct": source_ok and rating_ok is not False,
        "source_ok": source_ok,
        "rating_ok": rating_ok,
        "source_precision": precision,
        "lesson_coverage": found / len(lessons) if lessons else None,
        "lessons_found": found,
        "lessons_total": len(lessons),
    }
