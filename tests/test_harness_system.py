"""System scoring, sequential conversation state and evaluation execution tests."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from devaccess.agents.contracts import ConversationState, SupervisorResult
from evals import harness
from evals import harness as runner
from evals.system_scoring import score_system_row


def test_system_filter_keeps_conversations_and_mixed_questions() -> None:
    rows = [{"type": "single"}, {"type": "conversation"}]
    assert harness.supported_rows(rows, "supervisor") == rows


def test_conversation_passes_only_user_turn_and_application_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def fake(question_sw: str, state: ConversationState, **kwargs: Any) -> SupervisorResult:
        seen.append((question_sw, deepcopy(state)))
        state.history.append({"role": "user", "content": question_sw})
        return SupervisorResult(
            answer_sw="Jibu",
            values=OUTPUT["values"],
            sources=OUTPUT["sources"],
            state=state,
            steps=2,
            cost_usd=0.001,
        )

    monkeypatch.setattr(harness, "run_supervisor", fake)
    turn = ROW | {
        "question_sw": "swali",
        "question_en": "SECRET REFERENCE",
        "rewritten_en": "SECRET REWRITE",
    }
    row = {"id": "chat-a", "type": "conversation", "turns": [turn, turn]}
    output, correct = harness.run_one_system(row, max_iterations=12)
    assert correct
    assert len(output["turns"]) == 2
    assert output["steps"] == 4
    assert seen[0][1].history == []
    assert len(seen[1][1].history) == 1
    harness.run_one_system(row | {"id": "chat-b"})
    assert seen[2][1].history == []
    assert seen[2][1].conversation_id == "chat-b"
    assert all(question == "swali" for question, _ in seen)


def test_conversation_requires_every_turn_to_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake(*args: Any, **kwargs: Any) -> SupervisorResult:
        calls.append(1)
        return SupervisorResult(
            answer_sw="Jibu",
            values=OUTPUT["values"] if len(calls) == 1 else [],
            sources=OUTPUT["sources"],
        )

    monkeypatch.setattr(harness, "run_supervisor", fake)
    turn = ROW | {"question_sw": "swali"}
    output, correct = harness.run_one_system(
        {"id": "a", "type": "conversation", "turns": [turn, turn]}
    )
    assert not correct
    assert [t["correct"] for t in output["turns"]] == [True, False]


def test_oracle_english_is_rejected_for_supervisor() -> None:
    with pytest.raises(ValueError):
        harness._select_runner("supervisor", "translated", True)


def test_turn_summary_has_separate_denominator() -> None:
    output = {
        "turns": [
            {
                "correct": True,
                "latency_s": 1,
                "output": {"steps": 1, "cost_usd": 0, "stop_reason": "reported"},
                "score": {"correct": True},
            }
        ],
        "steps": 1,
        "cost_usd": 0,
        "stop_reason": "reported",
        "score": {"correct": True},
    }
    summary, _ = harness.evaluate([{"id": "a"}], lambda _: (output, True))
    assert summary["n"] == 1
    assert summary["conversation_turns"]["n"] == 1


def test_failed_turn_keeps_prior_outputs_and_is_counted_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake(*args: Any, **kwargs: Any) -> SupervisorResult:
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError("provider timeout")
        return SupervisorResult(
            answer_sw="Jibu", values=OUTPUT["values"], sources=OUTPUT["sources"]
        )

    monkeypatch.setattr(harness, "run_supervisor", fake)
    turn = ROW | {"question_sw": "swali"}
    row = {"id": "a", "type": "conversation", "turns": [turn, turn]}
    summary, records = harness.evaluate([row], harness.run_one_system)
    turns = records[0]["output"]["turns"]
    assert turns[0]["correct"]
    assert turns[1]["output"]["errors"] == ["TimeoutError"]
    assert summary["detail"]["errors"] == 1
    assert summary["conversation_turns"]["n"] == 2
    assert summary["conversation_turns"]["detail"]["errors"] == 1


ROW: dict[str, Any] = {
    "evidence_needed": ["data", "documents"],
    "asks_rating": True,
    "expected_data": [
        {"api": "sdg", "series": "S", "country": "Tanzania", "year": 2024, "value": 57}
    ],
    "expected_sources": [{"id": "doc-1", "lessons": []}],
    "expected_ratings": [{"doc_id": "doc-1", "rating": "unsatisfactory"}],
}


OUTPUT: dict[str, Any] = {
    "answer_sw": "Dai",
    "stop_reason": "reported",
    "data_missing": False,
    "values": [{"source": "sdg", "series": "S", "country": "Tanzania", "year": 2024, "value": 57}],
    "passages": [],
    "sources": [{"doc_id": "doc-1", "rating": "unsatisfactory"}],
}


def test_mixed_requires_both_parts_and_correct_rating() -> None:
    assert score_system_row(ROW, OUTPUT)["correct"]
    wrong_data = deepcopy(OUTPUT)
    wrong_data["values"][0]["year"] = 2023
    assert not score_system_row(ROW, wrong_data)["correct"]
    wrong_rating = deepcopy(OUTPUT)
    wrong_rating["sources"][0]["rating"] = "satisfactory"
    assert not score_system_row(ROW, wrong_rating)["correct"]


def test_data_only_does_not_require_documents() -> None:
    row = ROW | {"evidence_needed": ["data"]}
    assert score_system_row(row, OUTPUT | {"sources": []})["correct"]


def test_context_proxy_ignores_country_order_but_rejects_lost_country() -> None:
    state = {"place": "Tanzania and Kenya", "domain": "health", "topic": "mortality"}
    row = ROW | {"state": state}
    plan = state | {"place": "Kenya and Tanzania"}
    assert score_system_row(row, OUTPUT | {"plan": plan})["correct"]
    assert not score_system_row(row, OUTPUT | {"plan": plan | {"place": "Kenya"}})["correct"]


def test_gap_is_not_passed_by_silently_substituting_a_value() -> None:
    row = deepcopy(ROW)
    row["evidence_needed"] = ["data"]
    row["expected_data"][0]["value"] = None
    assert not score_system_row(row, OUTPUT | {"data_missing": True})["correct"]
    assert score_system_row(row, OUTPUT | {"values": [], "data_missing": True})["correct"]


def test_encoding_is_serialized_across_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    active = [0]
    peak = [0]
    requested: list[str] = []

    class Embedder:
        def encode(self, texts: list[str]) -> list[list[float]]:
            requested.extend(texts)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.005)
            active[0] -= 1
            return [[1.0] for _ in texts]

    monkeypatch.setattr(runner, "get_default_embedder", lambda: Embedder())
    shared = runner._SharedEmbedder()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: shared.encode(["text"]), range(8)))
    assert peak[0] == 1
    assert results == [[[1.0]]] * 8
    assert requested == ["text"]


def test_parallel_results_restore_dataset_order_and_mark_completion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def execute(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        time.sleep((3 - int(row["id"])) * 0.005)
        return {"score": {}, "steps": 1, "cost_usd": 0.001, "stop_reason": "reported"}, row[
            "id"
        ] != "1"

    out = tmp_path / "validation.json"
    runner.evaluate([{"id": str(i)} for i in range(3)], execute, workers=3, checkpoint_path=out)
    payload = json.loads(out.read_text())
    assert [r["id"] for r in payload["records"]] == ["0", "1", "2"]
    assert payload["summary"]["n"] == 3
    assert payload["summary"]["successes"] == 2
    assert payload["summary"]["execution"]["complete"] is True
    assert payload["summary"]["execution"]["concurrency"] == 3
