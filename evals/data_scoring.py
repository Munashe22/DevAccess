"""Score a Data Agent report against the eval row's expected data.

Both the agent and the no-tools baseline are scored here, so the comparison uses one
scorer. The scorer reads structured values (series, country, year, value), not prose,
so a fluent wrong answer cannot pass.

What each check shows when the system fails:
- indicator_ok: false when the agent used the wrong series, place, or country.
- value_ok: false when the right series was used but the number or year is wrong, for
  example a subgroup figure or an older year reported as the latest.
- gap_ok: false when data that does not exist was reported anyway, or was not flagged
  as missing. It is None on rows that have no gap.
A row is correct only if every expected entry is matched.
"""

import math
from typing import Any

REL_TOLERANCE: float = 0.005
ABS_TOLERANCE: float = 0.05


def _close(
    expected: float,
    got: Any,
) -> bool:
    """Compare two numbers with a small relative and absolute tolerance."""
    if not isinstance(got, int | float) or isinstance(got, bool):
        return False
    return math.isclose(expected, got, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE)


def _norm(
    text: Any,
) -> str:
    return str(text or "").strip().lower()


def _sdg_candidates(
    values: list[dict],
    entry: dict,
) -> list[dict]:
    """Return reported SDG values for the entry's series and country."""
    return [
        v
        for v in values
        if _norm(v.get("source")) == "sdg"
        and _norm(v.get("series")) == _norm(entry["series"])
        and _norm(v.get("country")) == _norm(entry["country"])
    ]


def _has_value(
    candidates: list[dict],
    year: int,
    expected: float,
) -> tuple[bool, bool]:
    """Return (any reported for the series, one matches year and value)."""
    matched = any(c.get("year") == year and _close(expected, c.get("value")) for c in candidates)
    return bool(candidates), matched


def _score_sdg(
    entry: dict,
    values: list[dict],
    data_missing: bool,
) -> dict[str, Any]:
    """Score one expected SDG entry."""
    candidates = _sdg_candidates(values, entry)
    if "first" in entry:
        reported, first = _has_value(candidates, entry["first"]["year"], entry["first"]["value"])
        _, latest = _has_value(candidates, entry["latest"]["year"], entry["latest"]["value"])
        return {"indicator_ok": reported, "value_ok": first and latest, "gap_ok": None}
    if entry["value"] is None:
        violating = [
            c
            for c in candidates
            if c.get("value") is not None
            and (entry.get("year") is None or c.get("year") == entry["year"])
        ]
        gap_ok = data_missing and not violating
        return {"indicator_ok": gap_ok, "value_ok": gap_ok, "gap_ok": gap_ok}
    reported, matched = _has_value(candidates, entry["year"], entry["value"])
    return {"indicator_ok": reported, "value_ok": matched, "gap_ok": None}


def _score_cckp(
    entry: dict,
    values: list[dict],
) -> dict[str, Any]:
    """Score one expected climate entry: every expected month must match."""
    reported = [
        v
        for v in values
        if _norm(v.get("source")) == "cckp"
        and _norm(v.get("place_code")) == _norm(entry["code"])
        and _norm(v.get("variable")) == _norm(entry["variable"])
    ]
    by_month = {str(v.get("month", "")).zfill(2): v.get("value") for v in reported}
    matched = all(
        _close(expected, by_month.get(month)) for month, expected in entry["months"].items()
    )
    return {"indicator_ok": bool(reported), "value_ok": matched, "gap_ok": None}


def score_data_row(
    row: dict[str, Any],
    values: list[dict],
    data_missing: bool,
) -> dict[str, Any]:
    """Score a structured report against a row's expected_data.

    Args:
        row: An eval row with expected_data.
        values: The values the system reported.
        data_missing: Whether the system said some data does not exist.

    Returns:
        A dict with correct, indicator_ok, value_ok, gap_ok (None if no gap on the row),
        and per-entry results.
    """
    entries = []
    for entry in row["expected_data"]:
        if entry["api"] == "sdg":
            entries.append(_score_sdg(entry, values, data_missing))
        else:
            entries.append(_score_cckp(entry, values))
    gap_checks = [e["gap_ok"] for e in entries if e["gap_ok"] is not None]
    return {
        "correct": all(e["value_ok"] for e in entries),
        "indicator_ok": all(e["indicator_ok"] for e in entries),
        "value_ok": all(e["value_ok"] for e in entries),
        "gap_ok": all(gap_checks) if gap_checks else None,
        "entries": entries,
    }
