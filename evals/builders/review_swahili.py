"""Export the Swahili questions for a speaker to review, and import their corrections.

Run it:
    uv run python -m evals.builders.review_swahili export
    uv run python -m evals.builders.review_swahili import \
        --csv evals/dataset/review/swahili_review.csv --reviewer "Name" --date 2026-10-30

`export` writes one CSV row per single question and per conversation turn. The speaker
fills in `verdict` (ok or fixed) and, for fixed, `corrected_sw`. `import` checks the file
and writes evals/dataset/review/swahili_corrections.jsonl, which build_eval_set.py
applies on the next build. Rows with a blank verdict are skipped and stay draft.
"""

import argparse
import csv
import json
import logging
from datetime import date as date_type
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

EVAL_SET_PATH: Path = Path("evals/dataset/eval_set.jsonl")
CSV_PATH: Path = Path("evals/dataset/review/swahili_review.csv")
CORRECTIONS_PATH: Path = Path("evals/dataset/review/swahili_corrections.jsonl")
COLUMNS: list[str] = [
    "id",
    "turn",
    "domain",
    "country",
    "question_en",
    "question_sw_draft",
    "verdict",
    "corrected_sw",
    "notes",
]
VERDICTS: frozenset[str] = frozenset({"ok", "fixed"})
# utf-8-sig writes a BOM so Excel opens Swahili accents correctly, and reads files
# saved either with or without one
ENCODING: str = "utf-8-sig"


def _review_rows(
    eval_rows: list[dict],
) -> list[dict[str, str]]:
    """Flatten singles and conversation turns into CSV rows."""
    out: list[dict[str, str]] = []
    for row in eval_rows:
        turns = row["turns"] if row["type"] == "conversation" else [row]
        for index, item in enumerate(turns, start=1):
            out.append(
                {
                    "id": row["id"],
                    "turn": str(index) if row["type"] == "conversation" else "",
                    "domain": row["domain"],
                    "country": row["country"],
                    "question_en": item["question_en"],
                    "question_sw_draft": item["question_sw"],
                    "verdict": "",
                    "corrected_sw": "",
                    "notes": "",
                }
            )
    return out


def export_csv(
    eval_path: Path,
    csv_path: Path,
) -> int:
    """Write the review sheet.

    Args:
        eval_path: The built eval set.
        csv_path: Where to write the CSV.

    Returns:
        The number of rows written.
    """
    eval_rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines()]
    rows = _review_rows(eval_rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding=ENCODING, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _parse_row(
    line_number: int,
    row: dict[str, str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Turn one reviewed CSV row into a correction, or an error message."""
    verdict = (row.get("verdict") or "").strip().lower()
    if not verdict:
        return None, None
    where = f"line {line_number} ({row.get('id')})"
    if verdict not in VERDICTS:
        return None, f"{where}: verdict '{verdict}' must be one of {sorted(VERDICTS)} or blank"
    corrected = (row.get("corrected_sw") or "").strip()
    if verdict == "fixed" and not corrected:
        return None, f"{where}: verdict is fixed but corrected_sw is empty"
    turn = (row.get("turn") or "").strip()
    draft = row["question_sw_draft"]
    correction = {
        "id": row["id"],
        "turn": int(turn) if turn else None,
        "verdict": verdict,
        "original_sw": draft,
        "question_sw": corrected if verdict == "fixed" else draft,
        "notes": (row.get("notes") or "").strip(),
    }
    return correction, None


def import_csv(
    csv_path: Path,
    reviewer: str,
    reviewed_on: str,
    out_path: Path,
) -> int:
    """Check a reviewed sheet and write the corrections file.

    Args:
        csv_path: The reviewed CSV.
        reviewer: Name of the Swahili speaker, recorded in the corrections.
        reviewed_on: Review date as YYYY-MM-DD.
        out_path: Where to write the JSONL corrections.

    Returns:
        The number of corrections written.

    Raises:
        ValueError: If the date is malformed or any row has a bad verdict.
    """
    date_type.fromisoformat(reviewed_on)
    corrections: list[dict[str, Any]] = []
    errors: list[str] = []
    with csv_path.open(encoding=ENCODING, newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            correction, error = _parse_row(line_number, row)
            if error:
                errors.append(error)
            elif correction:
                corrections.append({**correction, "reviewer": reviewer, "date": reviewed_on})
    if errors:
        raise ValueError("\n".join(errors))
    with out_path.open("w", encoding="utf-8") as handle:
        for correction in corrections:
            handle.write(json.dumps(correction, ensure_ascii=False) + "\n")
    return len(corrections)


def main() -> None:
    """Parse arguments and run export or import."""
    parser = argparse.ArgumentParser(description="Swahili review sheet export and import.")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Write the CSV for the speaker")
    export.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    export.add_argument("--csv", type=Path, default=CSV_PATH)
    load = sub.add_parser("import", help="Read the reviewed CSV into corrections")
    load.add_argument("--csv", type=Path, default=CSV_PATH)
    load.add_argument("--reviewer", required=True, help="Name of the Swahili speaker")
    load.add_argument("--date", required=True, help="Review date, YYYY-MM-DD")
    load.add_argument("--out", type=Path, default=CORRECTIONS_PATH)
    args = parser.parse_args()

    if args.command == "export":
        count = export_csv(args.eval_set, args.csv)
        logger.info(f"wrote {count} rows to {args.csv}")
        return
    count = import_csv(args.csv, args.reviewer, args.date, args.out)
    logger.info(f"wrote {count} corrections to {args.out}; now rebuild the eval set")


if __name__ == "__main__":
    main()
