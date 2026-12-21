"""Serve a fixed source catalogue through the normal data and document tools."""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from devaccess.tools import data, documents
from devaccess.tools.snapshot import SnapshotMiss

CATALOGUE_VERSION = 2
_TOKEN = re.compile(r"\w+")


def _tokens(
    text: str,
) -> list[str]:
    return _TOKEN.findall(text.lower())


def _search_tokens(
    record: dict[str, Any],
) -> list[str]:
    title = record["title"] or ""
    abstract = record["abstract"] or ""
    topic = record["domain"] or ""
    project = record["project_id"] or ""
    return _tokens(f"{title} {title} {project} {abstract} {topic}")


def _title_match(
    record: dict[str, Any],
    query: str,
) -> bool:
    title = _tokens(record["title"] or "")
    if title and title[0] == record["country"].lower():
        title = title[1:]
    return len(title) > 1 and f" {' '.join(title)} " in query


def _wds_record(
    record: dict[str, Any],
    texts: dict[str, str],
) -> dict[str, Any]:
    url = record["text_url"]
    return {
        "id": record["id"],
        "display_title": record["title"],
        "docty": record["doc_type"],
        "docdt": record["date"],
        "projectid": record["project_id"],
        "txturl": url if url in texts else None,
        "abstracts": {"cdata!": record["abstract"]},
    }


class CatalogueReplay:
    """Query archived World Bank reports and normalized numeric observations."""

    def __init__(
        self,
        payload: dict[str, Any],
    ) -> None:
        self._sdg = payload["numeric"]["sdg"]
        self._series = payload["series_descriptions"]
        self._text = payload["texts"]
        self._countries = {p["area"]: p["country"] for p in data.PLACES.values()}
        self._climate = {
            data.CCKP_URL.format(variable=row["variable"], code=row["code"]): row
            for row in payload["numeric"]["cckp"].values()
        }
        self._index = {}
        for country, code in documents.COUNTRY_CODES.items():
            records = sorted(
                (r for r in payload["documents"] if r["country"].lower() == country),
                key=lambda r: r["id"],
            )
            if records:
                self._index[code] = records, BM25Okapi([_search_tokens(r) for r in records])
        self.coverage = {
            "sdg_series_country_pairs": len(self._sdg),
            "cckp_geography_variable_pairs": len(self._climate),
            "world_bank_catalogue_records": len(payload["documents"]),
            "world_bank_texts": len(self._text),
            "world_bank_unavailable_texts": payload["unavailable_texts"],
        }

    def _document_search(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        code = params["countrycode_exact"]
        records, index = self._index[code]
        terms = _tokens(params["qterm"])
        query = f" {' '.join(terms)} "
        scores = index.get_scores(terms)
        doc_type = params.get("docty_exact")
        candidates = (
            (record, score)
            for record, score in zip(records, scores, strict=True)
            if score > 0 and (not doc_type or record["doc_type"] == doc_type)
        )
        matches = sorted(
            candidates, key=lambda pair: (not _title_match(pair[0], query), -pair[1], pair[0]["id"])
        )
        return {
            "documents": {
                row["id"]: _wds_record(row, self._text) for row, _ in matches[: params["rows"]]
            }
        }

    def _sdg_rows(
        self,
        series: str,
        country: str,
    ) -> dict[str, Any]:
        record = self._sdg.get(f"{series}:{country}")
        if record is None:
            return {"data": [], "snapshot_outside_scope": True}
        return {
            "snapshot_filters": record["filters"],
            "data": [
                {
                    "seriesDescription": self._series[series],
                    "timePeriodStart": row["year"],
                    "value": row["value"],
                    "attributes": {"Units": row["units"]},
                    "dimensions": record["filters"].copy(),
                }
                for row in record["values"]
            ],
        }

    def response(
        self,
        source: str,
        url: str,
        params: dict[str, Any],
    ) -> Any:
        """Answer a supported request from the catalogue and reject unknown endpoints."""
        if source == "document_search" and url == documents.WDS_URL:
            if params.get("countrycode_exact") in self._index:
                return self._document_search(params)
        if source == "document_text" and not params and url in self._text:
            return self._text[url][: documents.MAX_TEXT_CHARS]
        if source == "data":
            if url in self._climate and not params:
                row = self._climate[url]
                months = {f"1991-{month}": value for month, value in row["months"].items()}
                return {"data": {row["code"]: months}}
            if url == f"{data.SDG_BASE}/Series/List" and not params:
                return [{"code": code, "description": desc} for code, desc in self._series.items()]
            if url == f"{data.SDG_BASE}/Series/Data":
                country = self._countries.get(params.get("areaCode", ""))
                if country and params.get("seriesCode"):
                    return self._sdg_rows(params["seriesCode"], country)
        raise SnapshotMiss(f"no frozen catalogue response for {source} {url} {params}")
