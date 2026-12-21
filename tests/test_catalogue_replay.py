"""Offline coverage for normalized data and document searches in catalogue replay."""

import gzip
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from devaccess.tools import data, documents
from devaccess.tools.evidence_store import EvidenceStore
from devaccess.tools.snapshot import SnapshotMiss, SourceSnapshot, source_tool_enabled

REPORT_URL = "https://documents.worldbank.org/curated/en/123/text/fixture.txt"
REPORT_TEXT = "Monitoring project canal performance helped the irrigation teams plan repairs."


def _report(
    doc_id: str,
    title: str,
    domain: str,
    text_url: str | None = None,
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "title": title,
        "abstract": "",
        "domain": domain,
        "country": "Tanzania",
        "doc_type": documents.DOC_TYPES["icr"],
        "date": "2018-10-01",
        "project_id": f"P{doc_id}",
        "text_url": text_url,
    }


def test_catalogue_handles_new_queries_and_reports_archived_data_filters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def forbid_http(*args: Any, **kwargs: Any) -> None:
        pytest.fail("catalogue replay attempted live HTTP")

    monkeypatch.setattr(httpx, "get", forbid_http)
    for module in (documents, data):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "missing-cache")
    months = {f"{month:02d}": float(month) for month in range(1, 13)}
    payload = {
        "version": 2,
        "numeric": {
            "sdg": {
                "SE_TOT_CPLR:Tanzania": {
                    "filters": {"Education level": "PRIMAR", "Sex": "BOTHSEX"},
                    "values": [{"year": 2022, "value": 74.45085, "units": "PERCENT"}],
                }
            },
            "cckp": {
                "KEN:pr": {"code": "KEN", "variable": "pr", "months": months},
            },
        },
        "series_descriptions": {"SE_TOT_CPLR": "Education completion rate"},
        "documents": [
            _report("123", "Tanzania - Irrigation Canal Upgrade", "agriculture", REPORT_URL),
            _report("124", "Tanzania - Rural Roads", "infrastructure"),
            _report("125", "Tanzania - School Completion", "education"),
        ],
        "texts": {REPORT_URL: REPORT_TEXT},
        "unavailable_texts": {},
        "optional_tools": {"iati": False},
    }
    path = tmp_path / "catalogue.json.gz"
    path.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8")))
    snapshot = SourceSnapshot(path, replay=True)
    with snapshot.activate():
        assert not source_tool_enabled("iati", True)
        assert data.get_climate_monthly("Kenya")["months"] == months
        assert data.search_sdg_series("education completion")["matches"][0]["code"] == "SE_TOT_CPLR"
        education = data.get_sdg_data("SE_TOT_CPLR", "Tanzania", 2022)
        assert education["requested_year_value"]["value"] == 74.45085
        assert education["filters_applied"]["Education level"] == "PRIMAR"
        assert data.get_sdg_data("SE_TOT_CPLR", "Tanzania", 2022, {"Education level": "SECOND"})[
            "gap"
        ]
        assert data.get_sdg_data("OUT_OF_SCOPE", "Tanzania")["gap"]
        store = EvidenceStore()
        for query in ("irrigation canal", "ratings for Irrigation Canal Upgrade after completion"):
            found = documents._search(store, query, "Tanzania", "icr", 1)
            assert found["documents"][0]["doc_id"] == "123"
        assert not documents._search(store, "irrigation", "Tanzania", "review", 3)["documents"]
        assert documents._fetch_text(store.documents["123"]["text_url"]) == REPORT_TEXT
        assert snapshot.finish()["complete"]
        with pytest.raises(SnapshotMiss, match="no frozen catalogue response"):
            documents._fetch_text(REPORT_URL + ".unknown")
    report = snapshot.finish()
    assert len(report["misses"]) == 1
    assert not report["complete"]
