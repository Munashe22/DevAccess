"""Document tools: World Bank completion reports and reviews for Tanzania and Kenya.

search_documents queries the World Bank Documents API. read_passages downloads a found
document's plain text, splits it into passages and returns those that best match the
request. Both report failures as values (an "error" key) so the model can recover, and
both cache HTTP responses on disk.

The tools are built per run by build_document_tools because they share an
EvidenceStore. This module does not import evals/builders/pull_documents.py: the eval
ground truth must not share code with the system it scores.
"""

import hashlib
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from devaccess.retrieval.chunking import Chunk, chunk_document
from devaccess.retrieval.ranking import Ranker
from devaccess.tools.evidence_store import EvidenceStore
from devaccess.tools.snapshot import source_response
from devaccess.turn_runtime import remaining_timeout

logger = logging.getLogger(__name__)

CACHE_DIR: Path = Path(os.getenv("DEVACCESS_CACHE_DIR", ".cache/devaccess")) / "documents"
WDS_URL: str = "https://search.worldbank.org/api/v3/wds"
WDS_FIELDS: str = "id,docty,display_title,docdt,txturl,abstracts,projectid"
WDS_TIMEOUT_S: float = 30.0
TEXT_TIMEOUT_S: float = 60.0
MAX_TEXT_CHARS: int = 600_000
ABSTRACT_CHARS: int = 700
DEFAULT_ROWS: int = 5
MAX_ROWS: int = 10
MAX_DOCS_PER_READ: int = 3
COUNTRY_CODES: dict[str, str] = {"tanzania": "TZ", "kenya": "KE"}
DOC_TYPES: dict[str, str] = {
    "icr": "Implementation Completion and Results Report",
    "review": "Implementation Completion Report Review",
}


def _cache_file(
    kind: str,
    key: str,
    suffix: str,
) -> Path:
    return CACHE_DIR / kind / f"{hashlib.sha256(key.encode()).hexdigest()}{suffix}"


def _fetch_json(
    url: str,
    params: dict[str, Any],
) -> Any:
    """GET JSON through the disk cache.

    Raises:
        httpx.HTTPError: If the request fails.
        ValueError: If the body is not JSON.
    """

    def fetch() -> Any:
        path = _cache_file("search", json.dumps([url, sorted(params.items())]), ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        response = httpx.get(
            url, params=params, timeout=remaining_timeout(WDS_TIMEOUT_S), follow_redirects=True
        )
        response.raise_for_status()
        body = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
        return body

    return source_response("document_search", url, params, fetch)


def _fetch_text(
    url: str,
) -> str:
    """GET a plain-text document through the disk cache, truncated to MAX_TEXT_CHARS.

    Raises:
        httpx.HTTPError: If the request fails.
    """

    def fetch() -> str:
        path = _cache_file("text", url, ".txt")
        if path.exists():
            return path.read_text(encoding="utf-8")
        response = httpx.get(url, timeout=remaining_timeout(TEXT_TIMEOUT_S), follow_redirects=True)
        response.raise_for_status()
        text = response.text[:MAX_TEXT_CHARS]
        content_type = response.headers.get("content-type", "")
        if not content_type.lower().startswith("text/plain"):
            logger.warning(f"not caching {url}: content-type {content_type!r} is not text/plain")
            return text
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text

    return source_response("document_text", url, None, fetch)


def _clean_record(
    doc: dict[str, Any],
) -> dict[str, Any]:
    """Reduce an API record to what the agent and the store need."""
    abstracts = doc.get("abstracts")
    abstract = (abstracts.get("cdata!", "") if isinstance(abstracts, dict) else "") or ""
    return {
        "doc_id": str(doc["id"]),
        "title": doc.get("display_title", ""),
        "doc_type": doc.get("docty", ""),
        "date": str(doc.get("docdt", ""))[:10],
        "project_id": doc.get("projectid", ""),
        "abstract": " ".join(abstract.split())[:ABSTRACT_CHARS],
        "text_url": doc.get("txturl", ""),
    }


def _search_wds(
    query: str,
    country_code: str,
    doc_type: str,
    rows: int,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "format": "json",
        "qterm": query,
        "countrycode_exact": country_code,
        "rows": rows,
        "fl": WDS_FIELDS,
    }
    if doc_type:
        params["docty_exact"] = doc_type
    body = _fetch_json(WDS_URL, params)
    records = (body.get("documents") or {}).values()
    return [_clean_record(d) for d in records if isinstance(d, dict) and d.get("id")]


def _public(
    doc: dict[str, Any],
) -> dict[str, Any]:
    return {key: value for key, value in doc.items() if key != "text_url"}


def _search(
    store: EvidenceStore,
    query: str,
    country: str,
    doc_type: str,
    rows: int,
) -> dict[str, Any]:
    """Validate, search, record the results in the store and return them."""
    code = COUNTRY_CODES.get(country.strip().lower())
    if code is None:
        return {"error": f"unsupported country '{country}'", "supported": ["Kenya", "Tanzania"]}
    if doc_type and doc_type not in DOC_TYPES:
        return {"error": f"unknown doc_type '{doc_type}'", "allowed": ["", *DOC_TYPES]}
    if not query.strip():
        return {"error": "query is empty"}
    try:
        row_count = max(1, min(int(rows), MAX_ROWS))
    except (TypeError, ValueError):
        return {"error": f"rows must be a number from 1 to {MAX_ROWS}, got {rows!r}"}
    try:
        docs = _search_wds(query.strip(), code, DOC_TYPES.get(doc_type, ""), row_count)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(f"document search failed for {query!r}: {exc}")
        return {"error": f"document search failed: {exc}"}
    store.documents.update({d["doc_id"]: d for d in docs})
    if not docs:
        return {"documents": [], "note": "No documents matched. Try broader or other keywords."}
    return {"documents": [_public(d) for d in docs]}


def _load_chunks(
    doc_ids: list[str],
    store: EvidenceStore,
) -> tuple[list[Chunk], list[dict[str, str]]]:
    """Download and chunk each document, recording the ones that could not be read."""
    chunks: list[Chunk] = []
    failed: list[dict[str, str]] = []
    for doc_id in doc_ids:
        url = store.documents[doc_id].get("text_url")
        if not url:
            failed.append({"doc_id": doc_id, "reason": "no plain-text version"})
            continue
        try:
            text = _fetch_text(url)
        except httpx.HTTPError as exc:
            logger.warning(f"download failed for {doc_id}: {exc}")
            failed.append({"doc_id": doc_id, "reason": f"download failed: {exc}"})
            continue
        chunks.extend(chunk_document(doc_id, text))
    return chunks, failed


def _passage(
    chunk: Chunk,
    score: float,
    store: EvidenceStore,
) -> dict[str, Any]:
    doc = store.documents[chunk.doc_id]
    return {
        "passage_id": chunk.passage_id,
        "doc_id": chunk.doc_id,
        "title": doc["title"],
        "doc_type": doc["doc_type"],
        "date": doc["date"],
        "section": chunk.section,
        "text": chunk.text,
        "score": round(score, 4),
    }


def _read(
    store: EvidenceStore,
    rank: Ranker,
    doc_ids: str,
    focus: str,
) -> dict[str, Any]:
    """Validate, read, rank, record the passages in the store and return them."""
    ids = list(dict.fromkeys(i.strip() for i in doc_ids.split(",") if i.strip()))
    if not ids:
        return {"error": "no doc_ids given"}
    if len(ids) > MAX_DOCS_PER_READ:
        return {"error": f"at most {MAX_DOCS_PER_READ} documents per call"}
    unknown = [i for i in ids if i not in store.documents]
    if unknown:
        hint = "unknown doc_ids; call search_documents first and use its doc_id values"
        return {"error": hint, "unknown": unknown}
    if not focus.strip():
        return {"error": "focus is empty"}
    chunks, failed = _load_chunks(ids, store)
    if not chunks:
        return {"passages": [], "failed": failed, "note": "No text could be read."}
    passages = [_passage(c, s, store) for c, s in rank(chunks, focus.strip())]
    store.passages.update({p["passage_id"]: p for p in passages})
    return {"passages": passages, "failed": failed}


def build_document_tools(
    store: EvidenceStore,
    rank: Ranker,
) -> dict[str, Callable[..., dict[str, Any]]]:
    """Build the document tools for one run.

    Args:
        store: Where the tools record what they return.
        rank: Orders a document's passages against the English focus.

    Returns:
        The tools by name, ready for the registry's call_tool and tool_schema.
    """

    def search_documents(
        query: str,
        country: str,
        doc_type: str = "",
        rows: int = DEFAULT_ROWS,
    ) -> dict[str, Any]:
        """Search World Bank project completion reports and their reviews for Tanzania or Kenya. Use it first for any question about a project's results, rating or lessons. Returns each document's doc_id, title, type, date and abstract; the abstract usually states the outcome rating. It does not return full text; use read_passages for that.

        Args:
            query: Short English keywords: the project name if the question gives one, otherwise the topic, such as "rural water supply".
            country: Tanzania or Kenya.
            doc_type: Optional. "icr" for completion reports, "review" for completion report reviews, empty for both.
            rows: How many documents to return, 1 to 10.
        """
        return _search(store, query, country, doc_type, rows)

    def read_passages(
        doc_ids: str,
        focus: str,
    ) -> dict[str, Any]:
        """Read the full text of documents found by search_documents and return the passages that best match the focus, each with a passage_id to cite. Use it for lessons, reasons for success or failure, and results the abstract does not cover.

        Args:
            doc_ids: Comma-separated doc_id values from search_documents, at most 3.
            focus: English description of what to look for, such as "lessons learned about monitoring and evaluation".
        """
        return _read(store, rank, doc_ids, focus)

    return {fn.__name__: fn for fn in (search_documents, read_passages)}
