"""Tests for the World Bank document tools. HTTP is monkeypatched."""

from typing import Any

import httpx
import pytest

from devaccess.retrieval.chunking import Chunk
from devaccess.tools import documents
from devaccess.tools.documents import build_document_tools
from devaccess.tools.evidence_store import EvidenceStore

WDS_BODY: dict[str, Any] = {
    "total": 1,
    "documents": {
        "D27420049": {
            "id": "27420049",
            "docty": "Implementation Completion and Results Report",
            "display_title": "Tanzania - Agricultural Sector Development Project",
            "docdt": "2017-03-27T00:00:00Z",
            "txturl": "http://documents.worldbank.org/x.txt",
            "projectid": "P085752",
            "abstracts": {"cdata!": "Outcomes were moderately unsatisfactory."},
        },
        "facets": {},
    },
}
DOC_TEXT = "LESSONS LEARNED\n\nDesign the M&E system before appraisal.\n\nFunds came late."


def _first_two(chunks: list[Chunk], focus: str) -> list[tuple[Chunk, float]]:
    return [(c, 1.0) for c in chunks[:2]]


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> tuple[dict, EvidenceStore]:
    monkeypatch.setattr(documents, "_fetch_json", lambda url, params: WDS_BODY)
    monkeypatch.setattr(documents, "_fetch_text", lambda url: DOC_TEXT)
    store = EvidenceStore()
    return build_document_tools(store, _first_two), store


def test_search_returns_documents_and_records_them(tools):
    fns, store = tools
    result = fns["search_documents"](query="agriculture", country="Tanzania")
    assert [d["doc_id"] for d in result["documents"]] == ["27420049"]
    assert "text_url" not in result["documents"][0]
    assert store.documents["27420049"]["text_url"].endswith(".txt")


def test_search_rejects_an_unsupported_country_without_calling_the_api(monkeypatch):
    def fail(url: str, params: dict) -> dict:
        raise AssertionError("API should not be called")

    monkeypatch.setattr(documents, "_fetch_json", fail)
    fns = build_document_tools(EvidenceStore(), _first_two)
    result = fns["search_documents"](query="water", country="Uganda")
    assert "error" in result
    assert result["supported"] == ["Kenya", "Tanzania"]


def test_search_rejects_an_unknown_doc_type(tools):
    fns, _ = tools
    assert "error" in fns["search_documents"](query="water", country="Kenya", doc_type="memo")


def test_search_reports_http_failure_as_a_value(monkeypatch):
    def boom(url: str, params: dict) -> dict:
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(documents, "_fetch_json", boom)
    fns = build_document_tools(EvidenceStore(), _first_two)
    result = fns["search_documents"](query="water", country="Kenya")
    assert result["error"].startswith("document search failed")


def test_read_before_search_is_refused(tools):
    fns, _ = tools
    result = fns["read_passages"](doc_ids="27420049", focus="lessons")
    assert "search_documents" in result["error"]


def test_read_returns_ranked_passages_and_records_them(tools):
    fns, store = tools
    fns["search_documents"](query="agriculture", country="Tanzania")
    result = fns["read_passages"](doc_ids="27420049", focus="lessons")
    passage = result["passages"][0]
    assert passage["passage_id"] == "27420049:0"
    assert passage["section"] == "LESSONS LEARNED"
    assert passage["title"].startswith("Tanzania")
    assert "27420049:0" in store.passages


def test_read_records_documents_it_could_not_download(tools, monkeypatch):
    fns, _ = tools
    fns["search_documents"](query="agriculture", country="Tanzania")

    def boom(url: str) -> str:
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(documents, "_fetch_text", boom)
    result = fns["read_passages"](doc_ids="27420049", focus="lessons")
    assert result["passages"] == []
    assert result["failed"][0]["doc_id"] == "27420049"


def test_read_caps_documents_per_call(tools):
    fns, _ = tools
    result = fns["read_passages"](doc_ids="1,2,3,4", focus="lessons")
    assert "at most" in result["error"]


def test_float_rows_are_accepted_and_non_numeric_rows_return_an_error(tools):
    fns, _ = tools
    assert "documents" in fns["search_documents"](query="water", country="Kenya", rows=5.0)
    assert "error" in fns["search_documents"](query="water", country="Kenya", rows="x")


def test_non_dict_abstracts_give_an_empty_abstract():
    record = documents._clean_record({"id": 1, "abstracts": "plain string"})
    assert record["abstract"] == ""


def test_non_text_response_is_returned_but_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "CACHE_DIR", tmp_path)

    class Response:
        text = "<html>blocked</html>"
        headers = {"content-type": "text/html; charset=utf-8"}

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(documents.httpx, "get", lambda *a, **k: Response())
    assert documents._fetch_text("http://x/y.txt") == "<html>blocked</html>"
    assert not list(tmp_path.rglob("*.txt"))
