"""Tests for running the Evidence Agent through the harness. The agent is stubbed."""

from typing import Any

import pytest

from devaccess.agents.evidence_agent import EvidenceAgentResult
from evals import harness

ROWS: list[dict[str, Any]] = [
    {"id": "a", "type": "single", "evidence_needed": ["data"]},
    {"id": "b", "type": "single", "evidence_needed": ["documents"]},
    {"id": "c", "type": "single", "evidence_needed": ["data", "documents"]},
    {"id": "d", "type": "conversation", "turns": []},
]
ROW: dict[str, Any] = {
    "id": "q-011",
    "question_sw": "swali",
    "question_en": "question",
    "asks_rating": True,
    "expected_sources": [{"id": "27420049", "lessons": []}],
    "expected_ratings": [{"doc_id": "27420049", "rating": "moderately unsatisfactory"}],
}


def test_data_rows_are_unchanged_by_default():
    assert [r["id"] for r in harness.supported_rows(ROWS)] == ["a"]


def test_evidence_rows_are_single_questions_that_need_documents():
    assert [r["id"] for r in harness.supported_rows(ROWS, "evidence")] == ["b", "c"]


def test_run_one_evidence_scores_the_agent_result(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, Any] = {}

    def fake_agent(
        question_sw: str,
        request_en: str | None,
        route: str,
        max_iterations: int,
        max_budget_usd: float,
    ) -> EvidenceAgentResult:
        seen.update(
            question_sw=question_sw,
            request_en=request_en,
            route=route,
            max_iterations=max_iterations,
            max_budget_usd=max_budget_usd,
        )
        return EvidenceAgentResult(
            sources=[{"doc_id": "27420049", "rating": "moderately unsatisfactory"}],
            evidence_missing=False,
        )

    monkeypatch.setattr(harness, "run_evidence_agent", fake_agent)
    output, correct = harness.run_one_evidence(
        ROW, route="swahili", oracle_english=True, max_iterations=3, max_budget_usd=0.01
    )
    assert correct is True
    assert output["score"]["rating_ok"] is True
    assert output["expected_sources"] == ["27420049"]
    assert seen == {
        "question_sw": "swali",
        "request_en": "question",
        "route": "swahili",
        "max_iterations": 3,
        "max_budget_usd": 0.01,
    }


@pytest.mark.parametrize(
    ("agent", "route", "oracle", "label"),
    [
        ("data", "translated", False, "system"),
        ("evidence", "translated", False, "evidence-translated"),
        ("evidence", "swahili", True, "evidence-swahili-oracle"),
    ],
)
def test_runner_labels_name_the_configuration(agent: str, route: str, oracle: bool, label: str):
    _, got = harness._select_runner(agent, route, oracle, 8, 0.05)
    assert got == label


def test_detail_reports_mean_source_precision():
    records = [
        {
            "output": {
                "score": {"source_precision": 0.5},
                "stop_reason": "reported",
                "steps": 1,
                "cost_usd": 0.0,
            },
            "error": None,
        },
        {
            "output": {
                "score": {"source_precision": 1.0},
                "stop_reason": "reported",
                "steps": 1,
                "cost_usd": 0.0,
            },
            "error": None,
        },
    ]
    assert harness._detail(records)["mean_source_precision"] == 0.75


def test_failed_evidence_run_still_records_expected_sources():
    def boom(row: dict) -> tuple[Any, bool]:
        raise RuntimeError("x")

    _, records = harness.evaluate([ROW], boom, "evidence-translated")
    assert records[0]["expected"] == ROW["expected_sources"]


def test_select_runner_passes_ceilings_to_the_evidence_run(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, Any] = {}

    def fake_agent(question_sw: str, **kwargs: Any) -> EvidenceAgentResult:
        seen.update(kwargs)
        return EvidenceAgentResult()

    monkeypatch.setattr(harness, "run_evidence_agent", fake_agent)
    runner, _ = harness._select_runner("evidence", "translated", False, 4, 0.02)
    runner(ROW)
    assert seen["max_iterations"] == 4
    assert seen["max_budget_usd"] == 0.02
