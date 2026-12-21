"""Tests for the eval set: schema, composition, and the build from seeds.

The composition numbers come from the design document: 100 single questions and 30
conversations, 20 and 6 per domain, split in half for validation and test.

    uv run pytest tests/test_eval_set.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from evals.builders.build_eval_set import _apply_swahili_corrections
from evals.builders.review_swahili import COLUMNS, export_csv, import_csv
from evals.harness import DATASET_PATH, load_dataset
from evals.schema import DOMAINS, validate_row

DOCUMENTS_PATH: Path = Path("evals/dataset/source/documents.json")


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    """Every row in the eval set."""
    return load_dataset(DATASET_PATH)


def _singles(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["type"] == "single"]


def _conversations(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["type"] == "conversation"]


class TestComposition:
    """The set has the size and balance the design committed to."""

    def test_counts(self, rows):
        assert len(_singles(rows)) == 100
        assert len(_conversations(rows)) == 30

    def test_domains_are_balanced(self, rows):
        singles = Counter(row["domain"] for row in _singles(rows))
        conversations = Counter(row["domain"] for row in _conversations(rows))
        assert set(singles) == DOMAINS
        assert all(count == 20 for count in singles.values())
        assert all(count == 6 for count in conversations.values())

    def test_splits_are_half_and_half(self, rows):
        for subset in (_singles(rows), _conversations(rows)):
            counts = Counter(row["split"] for row in subset)
            assert abs(counts["validation"] - counts["test"]) <= len(DOMAINS)

    def test_ids_are_unique(self, rows):
        ids = [row["id"] for row in rows]
        assert len(ids) == len(set(ids))

    def test_hard_cases_are_present(self, rows):
        singles = _singles(rows)
        assert any(row["expected_gap"] for row in singles)
        assert any("comparison" in row["tags"] for row in singles)
        assert any(row["region"] == "Dodoma" for row in singles)


class TestGroundTruth:
    """Expected values come from the snapshots and are not invented."""

    def test_every_cited_document_is_in_the_catalogue(self, rows):
        catalogue = {doc["id"] for doc in json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))}
        turns = [t for row in _conversations(rows) for t in row["turns"]]
        for item in _singles(rows) + turns:
            for source in item["expected_sources"]:
                assert source["id"] in catalogue

    def test_gap_items_have_no_value(self, rows):
        for row in _singles(rows):
            if not row["expected_gap"]:
                continue
            assert any(entry.get("value") is None for entry in row["expected_data"])

    def test_non_gap_data_has_values(self, rows):
        for row in _singles(rows):
            if row["expected_gap"]:
                continue
            for entry in row["expected_data"]:
                assert entry.get("value") is not None or "latest" in entry or "months" in entry

    def test_nothing_is_marked_verified_yet(self, rows):
        """Flip this expectation only after a human has checked the labels."""
        assert all(row["status"] == "draft" for row in rows)


class TestConversations:
    """Conversations carry per-turn state for follow-up resolution."""

    def test_turn_counts(self, rows):
        for row in _conversations(rows):
            assert 2 <= len(row["turns"]) <= 3

    def test_every_turn_has_a_rewrite_and_state(self, rows):
        for row in _conversations(rows):
            for turn in row["turns"]:
                assert turn["rewritten_en"]
                assert {"place", "domain", "topic"} <= set(turn["state"])


class TestSchema:
    """validate_row catches the mistakes that would corrupt a run."""

    def test_missing_field_is_reported(self):
        assert validate_row({"id": "x"})

    def test_bad_domain_is_reported(self, rows):
        broken = {**rows[0], "domain": "sports"}
        assert any("bad domain" in problem for problem in validate_row(broken))

    def test_data_question_without_expected_data_is_reported(self, rows):
        row = next(r for r in _singles(rows) if "data" in r["evidence_needed"])
        broken = {**row, "expected_data": []}
        assert any("expected_data is empty" in problem for problem in validate_row(broken))

    def test_one_turn_conversation_is_reported(self, rows):
        row = _conversations(rows)[0]
        broken = {**row, "turns": row["turns"][:1]}
        assert any("turns" in problem for problem in validate_row(broken))


def test_split_filter(rows):
    test_rows = load_dataset(DATASET_PATH, split="test")
    assert test_rows
    assert all(row["split"] == "test" for row in test_rows)


class TestSwahiliReview:
    """The export, import and build steps for a speaker's corrections."""

    def test_export_has_a_row_per_question_and_turn(self, tmp_path):
        out = tmp_path / "review.csv"
        count = export_csv(DATASET_PATH, out)
        rows = load_dataset(DATASET_PATH)
        expected = sum(len(r["turns"]) if r["type"] == "conversation" else 1 for r in rows)
        assert count == expected == 176

    def test_import_accepts_ok_and_fixed_and_skips_blank(self, tmp_path):
        csv_path, out = tmp_path / "r.csv", tmp_path / "c.jsonl"
        export_csv(DATASET_PATH, csv_path)
        lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
        header = lines[0].split(",")
        assert header == COLUMNS
        rows = list(csv.DictReader(lines))
        rows[0]["verdict"] = "ok"
        rows[1]["verdict"] = "fixed"
        rows[1]["corrected_sw"] = "Swali lililosahihishwa"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        assert import_csv(csv_path, "Reviewer", "2026-10-30", out) == 2
        saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert saved[0]["question_sw"] == rows[0]["question_sw_draft"]
        assert saved[1]["question_sw"] == "Swali lililosahihishwa"

    def test_import_rejects_fixed_without_text(self, tmp_path):
        csv_path = tmp_path / "r.csv"
        export_csv(DATASET_PATH, csv_path)
        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
        rows[0]["verdict"] = "fixed"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match="corrected_sw is empty"):
            import_csv(csv_path, "Reviewer", "2026-10-30", tmp_path / "c.jsonl")

    def test_import_rejects_unknown_verdict(self, tmp_path):
        csv_path = tmp_path / "r.csv"
        export_csv(DATASET_PATH, csv_path)
        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
        rows[0]["verdict"] = "maybe"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match="must be one of"):
            import_csv(csv_path, "Reviewer", "2026-10-30", tmp_path / "c.jsonl")

    def test_corrections_mark_rows_validated(self):
        rows = [
            {
                "id": "q-001",
                "type": "single",
                "question_sw": "draft",
                "question_sw_status": "llm_draft_unvalidated",
            },
            {
                "id": "c-001",
                "type": "conversation",
                "turns": [
                    {"question_sw": "a", "question_sw_status": "llm_draft_unvalidated"},
                    {"question_sw": "b", "question_sw_status": "llm_draft_unvalidated"},
                ],
            },
        ]
        base = {"reviewer": "R", "date": "2026-10-30", "verdict": "fixed"}
        _apply_swahili_corrections(
            rows,
            [
                {**base, "id": "q-001", "turn": None, "original_sw": "draft", "question_sw": "new"},
                {**base, "id": "c-001", "turn": 1, "original_sw": "a", "question_sw": "a2"},
            ],
        )
        assert rows[0]["question_sw"] == "new"
        assert rows[0]["question_sw_status"] == "validated"
        assert rows[1]["turns"][0]["question_sw"] == "a2"
        assert rows[1]["question_sw_status"] == "partially_validated"

    def test_stale_correction_is_skipped(self):
        rows = [
            {
                "id": "q-001",
                "type": "single",
                "question_sw": "changed since review",
                "question_sw_status": "llm_draft_unvalidated",
            }
        ]
        _apply_swahili_corrections(
            rows,
            [
                {
                    "id": "q-001",
                    "turn": None,
                    "verdict": "ok",
                    "original_sw": "old draft",
                    "question_sw": "old draft",
                    "reviewer": "R",
                    "date": "2026-10-30",
                }
            ],
        )
        assert rows[0]["question_sw_status"] == "llm_draft_unvalidated"
