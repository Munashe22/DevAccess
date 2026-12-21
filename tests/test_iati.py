"""Tests for the IATI project results tool. HTTP, the clock and the date are faked."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from devaccess.tools import iati
from devaccess.tools.evidence_store import EvidenceStore

IATI_BODY: dict[str, Any] = {
    "response": {
        "docs": [
            {
                "iati_identifier": "XM-DAC-41122-TZ-1",
                "title_narrative": ["Rural water supply"],
                "reporting_org_narrative": ["UNICEF"],
                "activity_date_iso_date": ["2019-01-01", "2023-12-31"],
                "result_indicator_title_narrative": ["People with basic water"],
                "result_indicator_baseline_value": ["1000"],
                "result_indicator_period_target_value": ["50000"],
                "result_indicator_period_actual_value": ["42000"],
            }
        ]
    }
}


class FakeClock:
    """A clock whose sleep advances time instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeResponse:
    def __init__(self, status_code: int = 200, body: Any = None) -> None:
        self.status_code = status_code
        self._body = IATI_BODY if body is None else body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", iati.IATI_URL)
            raise httpx.HTTPStatusError(
                "bad", request=request, response=httpx.Response(self.status_code)
            )

    def json(self) -> Any:
        return self._body


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    clock = FakeClock()
    calls: list[dict[str, Any]] = []
    state: dict[str, Any] = {"status": 200, "date": "2026-11-17"}

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        calls.append(kwargs)
        return FakeResponse(state["status"])

    monkeypatch.setattr(iati, "CACHE_DIR", tmp_path / "iati")
    monkeypatch.setattr(iati, "_PACER", iati._Pacer())
    monkeypatch.setattr(iati, "_monotonic", clock.monotonic)
    monkeypatch.setattr(iati, "_sleep", clock.sleep)
    monkeypatch.setattr(iati, "_utc_today", lambda: state["date"])
    monkeypatch.setattr(iati.httpx, "get", fake_get)
    return {"clock": clock, "calls": calls, "state": state, "dir": tmp_path / "iati"}


def _params(q: str = "water") -> dict[str, Any]:
    return {"q": q, "rows": 5}


def test_search_returns_results_and_records_the_project(monkeypatch):
    monkeypatch.setattr(iati, "_fetch_iati", lambda params, key: IATI_BODY)
    store = EvidenceStore()
    tools = iati.build_iati_tools(store, "k")
    result = tools["search_project_results"](query="water", country="Tanzania")
    project = result["projects"][0]
    assert project["doc_id"] == "iati:XM-DAC-41122-TZ-1"
    assert project["results"]["aligned"] is True
    assert project["results"]["indicators"][0]["target"] == "50000"
    assert project["results"]["indicators"][0]["actual"] == "42000"
    assert "iati:XM-DAC-41122-TZ-1" in store.documents


def test_unsupported_country_is_an_error_value():
    tools = iati.build_iati_tools(EvidenceStore(), "k")
    assert "error" in tools["search_project_results"](query="water", country="Uganda")


def test_http_failure_is_an_error_value(monkeypatch):
    def boom(params: dict, key: str) -> dict:
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(iati, "_fetch_iati", boom)
    tools = iati.build_iati_tools(EvidenceStore(), "k")
    result = tools["search_project_results"](query="water", country="Kenya")
    assert result["error"].startswith("IATI search failed")


def test_query_is_reduced_to_words_before_it_reaches_solr():
    assert iati._solr_terms("water) OR (*:*") == "water OR"


def test_live_calls_close_together_are_spaced_apart(env):
    iati._fetch_iati(_params("a"), "k")
    iati._fetch_iati(_params("b"), "k")
    assert len(env["calls"]) == 2
    assert env["clock"].sleeps == [pytest.approx(iati.IATI_MIN_INTERVAL_S)]


def test_a_call_after_the_interval_does_not_wait(env):
    iati._fetch_iati(_params("a"), "k")
    env["clock"].now += iati.IATI_MIN_INTERVAL_S + 1
    iati._fetch_iati(_params("b"), "k")
    assert env["clock"].sleeps == []


def test_cache_hit_does_not_wait_or_count(env):
    iati._fetch_iati(_params("a"), "k")
    body = iati._fetch_iati(_params("a"), "k")
    assert body == IATI_BODY
    assert len(env["calls"]) == 1
    assert env["clock"].sleeps == []
    quota = json.loads((env["dir"] / iati.QUOTA_FILE).read_text())
    assert quota == {"date": "2026-11-17", "count": 1}


def test_quota_refuses_at_the_limit_without_calling_httpx(env):
    env["dir"].mkdir(parents=True)
    quota = {"date": "2026-11-17", "count": iati.IATI_DAILY_LIMIT}
    (env["dir"] / iati.QUOTA_FILE).write_text(json.dumps(quota))
    tools = iati.build_iati_tools(EvidenceStore(), "k")
    result = tools["search_project_results"](query="water", country="Kenya")
    assert "daily request limit" in result["error"]
    assert env["calls"] == []


def test_quota_resets_on_a_new_date(env):
    env["dir"].mkdir(parents=True)
    quota = {"date": "2026-11-16", "count": iati.IATI_DAILY_LIMIT}
    (env["dir"] / iati.QUOTA_FILE).write_text(json.dumps(quota))
    iati._fetch_iati(_params(), "k")
    saved = json.loads((env["dir"] / iati.QUOTA_FILE).read_text())
    assert saved == {"date": "2026-11-17", "count": 1}


def test_corrupt_quota_file_counts_as_zero(env, caplog):
    env["dir"].mkdir(parents=True)
    (env["dir"] / iati.QUOTA_FILE).write_text("not json")
    iati._fetch_iati(_params(), "k")
    saved = json.loads((env["dir"] / iati.QUOTA_FILE).read_text())
    assert saved["count"] == 1
    assert "quota" in caplog.text.lower()


def test_429_is_an_error_value_and_is_not_retried(env):
    env["state"]["status"] = 429
    tools = iati.build_iati_tools(EvidenceStore(), "k")
    result = tools["search_project_results"](query="water", country="Kenya")
    assert "rate limit" in result["error"].lower()
    assert len(env["calls"]) == 1
    assert env["clock"].sleeps == []


def test_values_are_not_paired_when_arrays_do_not_line_up():
    doc = {
        "iati_identifier": "X-1",
        "result_indicator_title_narrative": ["Wells built", "People served"],
        "result_indicator_period_actual_value": ["10", "12", "3000"],
    }
    results = iati._indicators(doc)
    assert results["aligned"] is False
    assert "indicators" not in results
    assert results["actual_values"] == ["10", "12", "3000"]
