"""Tests for the Evidence Agent scorer."""

from typing import Any

from evals.evidence_scoring import normalize_rating, score_evidence_row

LESSON = (
    "Some of the  lessons learned included: (i) It is important to design the M&E system "
    "prior to project appraisal; (ii) For projects mainstreamed into Government Systems, the "
    "Government's patterns for budget discussions and release of funds sh"
)
ROW: dict[str, Any] = {
    "id": "q-011",
    "asks_rating": True,
    "expected_sources": [{"id": "27420049", "lessons": [LESSON]}],
    "expected_ratings": [{"doc_id": "27420049", "rating": "moderately unsatisfactory"}],
}
GOOD_PASSAGE = {
    "doc_id": "27420049",
    "text": (
        "It is important to design the M&E system prior to project appraisal. For projects "
        "mainstreamed into government systems, budget discussions and the release of funds "
        "must follow government patterns."
    ),
}


def test_right_document_and_rating_is_correct():
    sources = [{"doc_id": "27420049", "rating": "Moderately-Unsatisfactory"}]
    score = score_evidence_row(ROW, sources, [GOOD_PASSAGE])
    assert score["correct"] is True
    assert score["source_ok"] is True
    assert score["rating_ok"] is True


def test_calling_a_failed_project_satisfactory_is_wrong():
    score = score_evidence_row(ROW, [{"doc_id": "27420049", "rating": "satisfactory"}], [])
    assert score["source_ok"] is True
    assert score["rating_ok"] is False
    assert score["correct"] is False


def test_another_document_is_wrong_even_with_the_right_rating():
    sources = [{"doc_id": "111", "rating": "moderately unsatisfactory"}]
    score = score_evidence_row(ROW, sources, [])
    assert score["source_ok"] is False
    assert score["correct"] is False


def test_document_found_only_through_passages_counts_as_found():
    row = {**ROW, "asks_rating": False}
    score = score_evidence_row(row, [], [GOOD_PASSAGE])
    assert score["source_ok"] is True
    assert score["rating_ok"] is None
    assert score["correct"] is True


def test_lesson_coverage_ignores_the_cut_off_word():
    score = score_evidence_row(ROW, [], [GOOD_PASSAGE])
    assert score["lesson_coverage"] == 1.0
    assert score["lessons_total"] == 1


def test_unrelated_passage_covers_no_lesson():
    score = score_evidence_row(ROW, [], [{"doc_id": "27420049", "text": "Roads were built."}])
    assert score["lesson_coverage"] == 0.0


def test_normalize_rating_rejects_text_outside_the_scale():
    assert normalize_rating("Highly_Satisfactory") == "highly satisfactory"
    assert normalize_rating("great") is None


def test_source_precision_is_the_share_of_found_documents_expected():
    sources = [{"doc_id": "27420049", "rating": "moderately unsatisfactory"}, {"doc_id": "1"}]
    score = score_evidence_row(ROW, sources, [])
    assert score["source_precision"] == 0.5
    assert score["correct"] is True


def test_source_precision_is_none_when_nothing_found():
    assert score_evidence_row(ROW, [], [])["source_precision"] is None


def test_null_expected_rating_is_not_scored():
    row = {**ROW, "expected_ratings": [{"doc_id": "27420049", "rating": None}]}
    assert score_evidence_row(row, [], [GOOD_PASSAGE])["rating_ok"] is None


def test_uncited_document_with_a_real_expected_rating_fails():
    score = score_evidence_row(ROW, [], [GOOD_PASSAGE])
    assert score["rating_ok"] is False
