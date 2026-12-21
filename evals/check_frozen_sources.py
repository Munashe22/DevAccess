"""Check that validation references resolve from a frozen catalogue without model calls."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from devaccess.tools import data, documents
from devaccess.tools.snapshot import SnapshotMiss, SourceSnapshot
from evals.builders.fetch_report_texts import CATALOGUE

DEFAULT_DATASET = Path("evals/dataset/eval_set.jsonl")


def _check_data(
    reference: dict[str, Any],
) -> bool:
    if reference["api"] == "cckp":
        place = reference["country"] if reference["region"] == "national" else reference["region"]
        months = data.get_climate_monthly(place, reference["variable"]).get("months", {})
        return all(months.get(month) == value for month, value in reference["months"].items())
    if reference["api"] != "sdg":
        raise ValueError(f"unknown reference API: {reference['api']}")
    series, country = reference["series"], reference["country"]
    observations = (
        (reference["first"], reference["latest"]) if "first" in reference else (reference,)
    )
    for expected in observations:
        result = data.get_sdg_data(series, country, expected["year"])
        if expected["value"] is None:
            if not result.get("gap") or "outside frozen" in result.get("note", ""):
                return False
        else:
            observation = result.get("requested_year_value", {})
            if any(observation.get(key) != expected[key] for key in ("year", "value", "units")):
                return False
    return True


def _check_references(
    rows: list[dict[str, Any]],
    urls: dict[str, str],
) -> tuple[Counter, list[dict[str, Any]]]:
    checked: Counter = Counter()
    failures = []
    for row in rows:
        for turn_number, turn in enumerate(row.get("turns", [row]), 1):
            location = {"id": row["id"], "turn": turn_number}
            for reference in turn.get("expected_data", []):
                checked["numeric"] += 1
                if not _check_data(reference):
                    failures.append(
                        location | {"reference": reference, "issue": "numeric mismatch"}
                    )
            for reference in turn.get("expected_sources", []):
                checked["reports"] += 1
                doc_id = reference["id"]
                try:
                    if urls.get(doc_id) and documents._fetch_text(urls[doc_id]).strip():
                        continue
                except SnapshotMiss:
                    pass
                failures.append(location | {"doc_id": doc_id, "issue": "report text unavailable"})
    return checked, failures


def main() -> None:
    """Write validation-source coverage and fail if any reference is unavailable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    parser.add_argument("--replay-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.dataset, args.catalogue, args.replay_snapshot)
    if any(path.resolve() == args.out.resolve() for path in inputs):
        parser.error("write the coverage report to a different path from its inputs")
    raw = args.dataset.read_bytes()
    rows = [
        row
        for line in raw.splitlines()
        if line.strip() and (row := json.loads(line))["split"] == "validation"
    ]
    if not rows:
        parser.error("the dataset has no validation rows")
    catalogue = json.loads(args.catalogue.read_bytes())
    urls = {row["id"]: row["text_url"] for row in catalogue if row["id"] and row["text_url"]}
    snapshot = SourceSnapshot(args.replay_snapshot, replay=True)
    with snapshot.activate():
        checked, failures = _check_references(rows, urls)
    report = {
        "split": "validation",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": dict(Counter(row["type"] for row in rows)),
        "conversation_turns": sum(len(row.get("turns", [])) for row in rows),
        "references_checked": dict(checked),
        "failures": failures,
        "source": snapshot.finish(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failures or not report["source"]["complete"]:
        raise SystemExit("validation needs additional source coverage; see the saved report")


if __name__ == "__main__":
    main()
