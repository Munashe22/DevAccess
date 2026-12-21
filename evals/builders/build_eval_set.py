"""Build evals/dataset/eval_set.jsonl from the seed items and the API snapshots.

Run it:
    uv run python -m evals.builders.pull_documents
    uv run python -m evals.builders.pull_data
    uv run python -m evals.builders.build_eval_set

Expected values, years and document facts come from the snapshots, never from the
seed file. Items whose data does not exist are marked expected_gap so the system is
scored on saying so. Split assignment is fixed by SEED, stratified by domain, and
must not change once tuning starts.
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from evals.builders.seed_items import CONVERSATIONS, SINGLES
from evals.schema import validate_row

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

SOURCE_DIR: Path = Path("evals/dataset/source")
CORRECTIONS_PATH: Path = Path("evals/dataset/review/swahili_corrections.jsonl")
OUT_PATH: Path = Path("evals/dataset/eval_set.jsonl")
SEED: int = 6725
MAX_FACT_CHARS: int = 240
RATING_PATTERN: re.Pattern[str] = re.compile(
    r"(highly satisfactory|moderately satisfactory|moderately unsatisfactory|"
    r"highly unsatisfactory|unsatisfactory|satisfactory)",
    re.IGNORECASE,
)
RATING_CONTEXT: re.Pattern[str] = re.compile(r"\b(rated|ratings?|outcomes?)\b", re.IGNORECASE)
ASKS_RATING: re.Pattern[str] = re.compile(
    r"\b(rated|rating|outcomes|turn out|turned out|perform|fall short|fail|failed|"
    r"achieve|achieved|do well|did well)\b",
    re.IGNORECASE,
)
STATUS: dict[str, str] = {
    "status": "draft",
    "question_sw_status": "llm_draft_unvalidated",
    "ground_truth_status": "api_pulled_unverified",
}


def _sentences(
    text: str,
) -> list[str]:
    """Split an abstract into sentences."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _doc_record(
    doc: dict,
) -> dict[str, Any]:
    """Reduce a catalogue document to expected source, rating and lesson facts."""
    sentences = _sentences(doc["abstract"])
    rating_sentence = next((s for s in sentences if RATING_CONTEXT.search(s)), "")
    match = RATING_PATTERN.search(rating_sentence)
    start = next((i for i, s in enumerate(sentences) if "lessons" in s.lower()), None)
    lessons = [] if start is None else [s[:MAX_FACT_CHARS] for s in sentences[start : start + 2]]
    return {
        "id": doc["id"],
        "title": doc["title"],
        "doc_type": doc["doc_type"],
        "date": (doc["date"] or "")[:10],
        "rating": match.group(1).lower() if match else None,
        "rating_sentence": rating_sentence[:MAX_FACT_CHARS],
        "rating_verified": False,
        "lessons": lessons,
    }


def _sdg_entry(
    snapshot: dict,
    series: str,
    country: str,
    year: int | str | None,
) -> tuple[dict, list[str], bool]:
    """Resolve one SDG spec into an expected_data entry, facts, and a gap flag."""
    record = snapshot["sdg"][f"{series}:{country}"]
    values = record["values"]
    base = {"api": "sdg", "series": series, "label": record["label"], "country": country}
    if not values:
        entry = {**base, "year": None, "value": None, "units": None}
        return entry, [f"No {record['label']} data exists for {country}"], True
    if year == "range":
        first, last = values[0], values[-1]
        entry = {**base, "first": first, "latest": last, "units": last["units"]}
        fact = (
            f"{country} {record['label']}: {first['value']:.1f} in {first['year']}, "
            f"{last['value']:.1f} in {last['year']} ({last['units']})"
        )
        return entry, [fact], False
    chosen = values[-1] if year is None else next((v for v in values if v["year"] == year), None)
    if chosen is None:
        entry = {**base, "year": year, "value": None, "units": values[-1]["units"]}
        return entry, [f"No {record['label']} value for {country} in {year}"], True
    entry = {**base, "year": chosen["year"], "value": chosen["value"], "units": chosen["units"]}
    fact = (
        f"{country} {record['label']}: {chosen['value']:.1f} in {chosen['year']} "
        f"({chosen['units']})"
    )
    return entry, [fact], False


def _cckp_entry(
    snapshot: dict,
    code: str,
    variable: str,
    first: str,
    last: str,
) -> tuple[dict, list[str]]:
    """Resolve one climate spec into an expected_data entry and a fact."""
    record = snapshot["cckp"][f"{code}:{variable}"]
    months = {m: v for m, v in record["months"].items() if first <= m <= last}
    entry = {
        "api": "cckp",
        "code": code,
        "variable": variable,
        "label": record["label"],
        "region": record["region"],
        "country": record["country"],
        "period": record["period"],
        "months": months,
    }
    listing = ", ".join(f"{m}: {v}" for m, v in months.items())
    fact = f"{record['region']} {record['label']}, {record['period']} ({listing})"
    return entry, [fact]


def _resolve(
    item: dict,
    snapshot: dict,
    docs: dict[str, dict],
) -> dict[str, Any]:
    """Resolve one seed's evidence specs against the snapshots."""
    data: list[dict] = []
    facts: list[str] = []
    gap = False
    for series, country, year in item.get("sdg", []):
        entry, fact, is_gap = _sdg_entry(snapshot, series, country, year)
        data.append(entry)
        facts += fact
        gap = gap or is_gap
    for code, variable, first, last in item.get("cckp", []):
        entry, fact = _cckp_entry(snapshot, code, variable, first, last)
        data.append(entry)
        facts += fact
    sources = [_doc_record(docs[doc_id]) for doc_id in item.get("docs", [])]
    for source in sources:
        facts += source["lessons"]
    evidence = (["data"] if data else []) + (["documents"] if sources else [])
    return {
        "evidence_needed": evidence,
        "expected_data": data,
        "expected_sources": sources,
        "expected_facts": facts,
        "expected_ratings": [{"doc_id": s["id"], "rating": s["rating"]} for s in sources],
        "expected_gap": gap,
        "asks_rating": bool(sources) and bool(ASKS_RATING.search(item.get("question_en", ""))),
    }


def _assign_splits(
    rows: list[dict],
) -> None:
    """Assign validation or test, half each per domain, from a fixed seed."""
    rng = random.Random(SEED)
    for domain in sorted({row["domain"] for row in rows}):
        group = [row for row in rows if row["domain"] == domain]
        rng.shuffle(group)
        cut = len(group) // 2
        for index, row in enumerate(group):
            row["split"] = "validation" if index < cut else "test"


def _apply_swahili_corrections(
    rows: list[dict],
    corrections: list[dict],
) -> None:
    """Apply a speaker's review to the Swahili questions, in place.

    A correction applies only if the draft it was written against is still the current
    text. If the seed changed after review, the row stays draft and a warning is logged.
    """
    by_id = {row["id"]: row for row in rows}
    for correction in corrections:
        row = by_id.get(correction["id"])
        if row is None:
            logger.warning(f"correction for unknown id {correction['id']}")
            continue
        turn = correction["turn"]
        target = row if turn is None else row["turns"][turn - 1]
        if target["question_sw"] != correction["original_sw"]:
            logger.warning(f"{correction['id']} turn {turn}: seed changed since review, skipped")
            continue
        target["question_sw"] = correction["question_sw"]
        target["question_sw_status"] = "validated"
        target["question_sw_reviewer"] = correction["reviewer"]
        target["question_sw_reviewed"] = correction["date"]
    for row in rows:
        if row["type"] != "conversation":
            continue
        states = {turn["question_sw_status"] for turn in row["turns"]}
        if states == {"validated"}:
            row["question_sw_status"] = "validated"
        elif "validated" in states:
            row["question_sw_status"] = "partially_validated"


def _load(
    name: str,
) -> Any:
    """Read one snapshot file."""
    return json.loads((SOURCE_DIR / name).read_text(encoding="utf-8"))


def build() -> list[dict]:
    """Build every eval row from the seeds and snapshots.

    Returns:
        Single questions first, then conversations, each validated.

    Raises:
        ValueError: If any row fails schema validation or cites an unknown document.
    """
    snapshot = _load("data_snapshot.json")
    docs = {doc["id"]: doc for doc in _load("documents.json")}
    rows: list[dict] = []
    for number, item in enumerate(SINGLES, start=1):
        rows.append(
            {
                "id": f"q-{number:03d}",
                "type": "single",
                "domain": item["domain"],
                "country": item["country"],
                "region": item["region"],
                "question_sw": item["question_sw"],
                "question_en": item["question_en"],
                "tags": item["tags"],
                **_resolve(item, snapshot, docs),
                **STATUS,
            }
        )
    for number, item in enumerate(CONVERSATIONS, start=1):
        turns = [
            {
                **turn,
                **_resolve(turn, snapshot, docs),
                "question_sw_status": STATUS["question_sw_status"],
            }
            for turn in item["turns"]
        ]
        for turn in turns:
            for key in ("sdg", "cckp", "docs"):
                turn.pop(key, None)
        rows.append(
            {
                "id": f"c-{number:03d}",
                "type": "conversation",
                "domain": item["domain"],
                "country": item["country"],
                "tags": item["tags"],
                "turns": turns,
                **STATUS,
            }
        )
    if CORRECTIONS_PATH.exists():
        lines = CORRECTIONS_PATH.read_text(encoding="utf-8").splitlines()
        _apply_swahili_corrections(rows, [json.loads(line) for line in lines if line.strip()])
    for kind in ("single", "conversation"):
        _assign_splits([row for row in rows if row["type"] == kind])
    problems = [p for row in rows for p in validate_row(row)]
    if problems:
        raise ValueError("\n".join(problems))
    return rows


def main() -> None:
    """Build the eval set and write it as JSONL."""
    parser = argparse.ArgumentParser(description="Build the eval set from seeds and snapshots.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output JSONL")
    args = parser.parse_args()

    rows = build()
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    singles = sum(1 for row in rows if row["type"] == "single")
    logger.info(f"wrote {singles} singles and {len(rows) - singles} conversations to {args.out}")


if __name__ == "__main__":
    main()
