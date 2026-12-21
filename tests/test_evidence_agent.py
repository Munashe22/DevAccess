"""Tests for the Evidence Agent's control flow and report checking. Offline."""

from typing import Any

import pytest

from devaccess.agents.evidence_agent import run_evidence_agent
from devaccess.tools import documents
from tests.stubs import KeywordEmbedder, RecordingEmbedder, ScriptedClient, tool_call_reply
from tests.test_document_tools import WDS_BODY

QUESTION = (
    'Je, mradi wa "Agricultural Sector Development Project" nchini Tanzania ulifikia matokeo yake?'
)
DOC_TEXT = (
    "TANZANIA - AGRICULTURAL SECTOR DEVELOPMENT PROJECT\n\n"
    "LESSONS LEARNED\n\n"
    "It is important to design the M&E system prior to project appraisal."
)
REPORT: dict[str, Any] = {
    "answer_sw": "Mradi ulipimwa kuwa wa kuridhisha kwa kiasi kidogo.",
    "evidence_missing": False,
    "missing_reason": "none",
    "passage_ids": ["27420049:0", "made-up:9"],
    "sources": [
        {"doc_id": "27420049", "rating": "Moderately Unsatisfactory"},
        {"doc_id": "999", "rating": "satisfactory"},
    ],
}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(documents, "_fetch_json", lambda url, params: WDS_BODY)
    monkeypatch.setattr(documents, "_fetch_text", lambda url: DOC_TEXT)


def _script(report: dict[str, Any]) -> ScriptedClient:
    return ScriptedClient(
        [
            tool_call_reply("search_documents", {"query": "agriculture", "country": "Tanzania"}),
            tool_call_reply(
                "read_passages", {"doc_ids": "27420049", "focus": "lessons learned"}, "c2"
            ),
            tool_call_reply("report_evidence", report, "c3"),
        ]
    )


def test_agent_keeps_only_passages_and_sources_its_tools_returned():
    result = run_evidence_agent(QUESTION, client=_script(REPORT), embedder=KeywordEmbedder())
    assert result.stop_reason == "reported"
    assert [p["passage_id"] for p in result.passages] == ["27420049:0"]
    assert result.unknown_passage_ids == ["made-up:9"]
    assert [s["doc_id"] for s in result.sources] == ["27420049"]
    assert result.sources[0]["rating"] == "moderately unsatisfactory"
    assert result.unknown_source_ids == ["999"]
    assert result.evidence_missing is False


@pytest.mark.parametrize(
    ("route", "expected_query"), [("translated", "lessons learned"), ("swahili", QUESTION)]
)
def test_route_decides_the_embedding_query(route: str, expected_query: str):
    embedder = RecordingEmbedder()
    run_evidence_agent(QUESTION, route=route, client=_script(REPORT), embedder=embedder)
    assert embedder.queries == [expected_query]


def test_no_report_means_evidence_is_missing():
    client = ScriptedClient([])
    result = run_evidence_agent(
        QUESTION, client=client, embedder=KeywordEmbedder(), max_iterations=2
    )
    assert result.stop_reason == "step_limit"
    assert result.evidence_missing is True
    assert result.passages == []


def test_english_request_is_passed_to_the_model():
    client = _script(REPORT)
    run_evidence_agent(
        QUESTION, request_en="Did it reach its outcomes?", client=client, embedder=KeywordEmbedder()
    )
    assert "Did it reach its outcomes?" in client.seen[0][1]["content"]


def test_unknown_route_is_rejected():
    with pytest.raises(ValueError):
        run_evidence_agent(QUESTION, route="french", client=ScriptedClient([]))


def test_model_claiming_evidence_with_all_citations_dropped_is_missing():
    report = {
        **REPORT,
        "passage_ids": ["made-up:9"],
        "sources": [{"doc_id": "999", "rating": "satisfactory"}],
    }
    result = run_evidence_agent(QUESTION, client=_script(report), embedder=KeywordEmbedder())
    assert result.evidence_missing is True
    assert result.missing_reason == "not_found"


def test_model_flag_missing_is_kept():
    report = {**REPORT, "evidence_missing": True, "missing_reason": "not_relevant"}
    result = run_evidence_agent(QUESTION, client=_script(report), embedder=KeywordEmbedder())
    assert result.evidence_missing is True
    assert result.missing_reason == "not_relevant"


def test_ceiling_stop_sets_missing_reason_stopped():
    result = run_evidence_agent(
        QUESTION, client=ScriptedClient([]), embedder=KeywordEmbedder(), max_iterations=2
    )
    assert result.missing_reason == "stopped"


def test_duplicate_sources_are_kept_once():
    report = {
        **REPORT,
        "sources": [
            {"doc_id": "27420049", "rating": "satisfactory"},
            {"doc_id": "27420049", "rating": "unsatisfactory"},
        ],
    }
    result = run_evidence_agent(QUESTION, client=_script(report), embedder=KeywordEmbedder())
    assert [s["rating"] for s in result.sources] == ["satisfactory"]
