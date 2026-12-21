"""IATI tool: results that UN agencies and donors report for their projects.

Each IATI activity can list result indicators with baseline, target and actual values.
Actual values are often free text and may be years old, so the tool returns the
activity dates and the agent must state how recent the evidence is.

Needs IATI_API_KEY. The Evidence Agent registers this tool only when the key is set.

Subscription limits. The key is on the "Exploratory" tier: at most 1 request per
second and 500 requests per day. This module keeps the process under both:

- Pacing: before every live request, a module-level pacer waits until at least
  IATI_MIN_INTERVAL_S seconds have passed since the previous one.
- Daily quota: live requests are counted per UTC day in CACHE_DIR/quota.json. At
  IATI_DAILY_LIMIT (a margin under 500) the tool refuses before sending.
- HTTP 429: never retried. The tool returns an error value instead.
- Cache hits are free: they neither wait nor count.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from devaccess.tools.evidence_store import EvidenceStore
from devaccess.tools.snapshot import source_response
from devaccess.turn_runtime import remaining_timeout

logger = logging.getLogger(__name__)

CACHE_DIR: Path = Path(os.getenv("DEVACCESS_CACHE_DIR", ".cache/devaccess")) / "iati"
IATI_URL: str = "https://api.iatistandard.org/datastore/activity/select"
IATI_FIELDS: str = (
    "iati_identifier,title_narrative,reporting_org_narrative,activity_date_iso_date,"
    "result_indicator_title_narrative,result_indicator_baseline_value,"
    "result_indicator_period_target_value,result_indicator_period_actual_value"
)
IATI_TIMEOUT_S: float = 30.0
IATI_ROWS: int = 5
MAX_INDICATORS: int = 5
_VALUE_FIELDS: dict[str, str] = {
    "baseline": "result_indicator_baseline_value",
    "target": "result_indicator_period_target_value",
    "actual": "result_indicator_period_actual_value",
}
COUNTRY_CODES: dict[str, str] = {"tanzania": "TZ", "kenya": "KE"}
IATI_TIER_DAILY_CAP: int = 500
IATI_DAILY_LIMIT: int = 450
IATI_MIN_INTERVAL_S: float = 1.1
QUOTA_FILE: str = "quota.json"
HTTP_TOO_MANY_REQUESTS: int = 429
_NOT_WORD: re.Pattern[str] = re.compile(r"[^\w\s]")


class IatiLimitError(Exception):
    """A subscription limit stopped the request. The message is safe to show the model."""


class _Pacer:
    """Spaces live requests so consecutive ones are at least `interval` seconds apart."""

    def __init__(
        self,
        interval: float = IATI_MIN_INTERVAL_S,
    ) -> None:
        self._interval = interval
        self._next_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next request is allowed."""
        with self._lock:
            now = _monotonic()
            delay = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._interval
        if delay:
            _sleep(delay)


_PACER: _Pacer = _Pacer()
_QUOTA_LOCK: threading.Lock = threading.Lock()


def _monotonic() -> float:
    return time.monotonic()


def _sleep(
    seconds: float,
) -> None:
    time.sleep(seconds)


def _utc_today() -> str:
    return datetime.now(UTC).date().isoformat()


def _read_count(
    path: Path,
    today: str,
) -> int:
    """Return today's request count. A missing or corrupt file counts as 0."""
    if not path.exists():
        return 0
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return int(saved["count"]) if saved["date"] == today else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(f"IATI quota file {path} is unreadable, counting from 0: {exc}")
        return 0


def _reserve_request() -> None:
    """Count one live request against today's quota, or refuse.

    Raises:
        IatiLimitError: If today's count has reached IATI_DAILY_LIMIT.
    """
    path = CACHE_DIR / QUOTA_FILE
    today = _utc_today()
    with _QUOTA_LOCK:
        count = _read_count(path, today)
        if count >= IATI_DAILY_LIMIT:
            raise IatiLimitError(
                f"IATI daily request limit reached ({IATI_DAILY_LIMIT} of "
                f"{IATI_TIER_DAILY_CAP}); try again tomorrow"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"date": today, "count": count + 1}), encoding="utf-8")


def _fetch_iati(
    params: dict[str, Any],
    key: str,
) -> Any:
    """GET from the IATI Datastore through the disk cache, within the tier limits.

    Raises:
        IatiLimitError: If the daily quota is used up or IATI answered 429.
        httpx.HTTPError: If the request fails.
        ValueError: If the body is not JSON.
    """

    def fetch() -> Any:
        cache_key = json.dumps(sorted(params.items()))
        path = CACHE_DIR / f"{hashlib.sha256(cache_key.encode()).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        _reserve_request()
        _PACER.wait()
        headers = {"Ocp-Apim-Subscription-Key": key}
        response = httpx.get(
            IATI_URL, params=params, headers=headers, timeout=remaining_timeout(IATI_TIMEOUT_S)
        )
        if response.status_code == HTTP_TOO_MANY_REQUESTS:
            logger.warning("IATI answered 429; not retrying")
            raise IatiLimitError("IATI rate limit hit (HTTP 429); do not retry now")
        response.raise_for_status()
        body = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
        return body

    return source_response("iati", IATI_URL, params, fetch)


def _solr_terms(
    query: str,
) -> str:
    """Keep only words, so the model's text cannot change the Solr query's structure."""
    return " ".join(_NOT_WORD.sub(" ", query).split())


def _first(
    value: Any,
) -> str:
    return str(value[0]) if isinstance(value, list) and value else str(value or "")


def _indicators(
    doc: dict[str, Any],
) -> dict[str, Any]:
    """Return result indicators, paired with their values only when pairing is safe.

    The Datastore flattens each field into its own array and leaves out missing values,
    and one indicator can have several periods. Values are paired with titles only when
    every value array has exactly one entry per title. Otherwise the arrays are returned
    as they are, marked unaligned, so a number is never attached to the wrong indicator.
    """
    titles = [str(t) for t in doc.get("result_indicator_title_narrative") or []]
    columns = {
        name: [str(v) for v in doc.get(field) or []] for name, field in _VALUE_FIELDS.items()
    }
    aligned = all(len(values) in (0, len(titles)) for values in columns.values())
    if aligned:
        pairs = [
            {"indicator": title}
            | {name: values[i] if values else "" for name, values in columns.items()}
            for i, title in enumerate(titles[:MAX_INDICATORS])
        ]
        return {"aligned": True, "indicators": pairs}
    return {
        "aligned": False,
        "note": "Values could not be matched to indicators one to one; do not pair them.",
        "indicator_titles": titles[:MAX_INDICATORS],
    } | {f"{name}_values": values[:MAX_INDICATORS] for name, values in columns.items()}


def _project(
    doc: dict[str, Any],
) -> dict[str, Any]:
    dates = doc.get("activity_date_iso_date") or []
    return {
        "doc_id": f"iati:{doc['iati_identifier']}",
        "title": _first(doc.get("title_narrative")),
        "doc_type": "IATI activity",
        "date": str(max(dates))[:10] if dates else "",
        "reporting_org": _first(doc.get("reporting_org_narrative")),
        "results": _indicators(doc),
    }


def _search(
    store: EvidenceStore,
    key: str,
    query: str,
    country: str,
) -> dict[str, Any]:
    code = COUNTRY_CODES.get(country.strip().lower())
    if code is None:
        return {"error": f"unsupported country '{country}'", "supported": ["Kenya", "Tanzania"]}
    terms = _solr_terms(query)
    if not terms:
        return {"error": "query is empty"}
    params = {
        "q": f"recipient_country_code:{code} AND title_narrative:({terms})",
        "fl": IATI_FIELDS,
        "rows": IATI_ROWS,
        "wt": "json",
    }
    try:
        body = _fetch_iati(params, key)
    except IatiLimitError as exc:
        logger.warning(f"IATI search for {query!r} refused: {exc}")
        return {"error": str(exc)}
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(f"IATI search failed for {query!r}: {exc}")
        return {"error": f"IATI search failed: {exc}"}
    docs = [d for d in (body.get("response") or {}).get("docs", []) if d.get("iati_identifier")]
    projects = [_project(d) for d in docs]
    store.documents.update({p["doc_id"]: p for p in projects})
    if not projects:
        return {"projects": [], "note": "No projects matched. Try broader keywords."}
    return {"projects": projects}


def build_iati_tools(
    store: EvidenceStore,
    api_key: str,
) -> dict[str, Callable[..., dict[str, Any]]]:
    """Build the IATI tool for one run.

    Args:
        store: Where the tool records the projects it returns.
        api_key: IATI Datastore subscription key.

    Returns:
        The tool by name.
    """

    def search_project_results(
        query: str,
        country: str,
    ) -> dict[str, Any]:
        """Search projects that UN agencies and donors report to IATI in Tanzania or Kenya, with each project's result indicators: baseline, target and actual values. Use it for what a non-World Bank project achieved against its targets. Values are often free text and may be old; always state the project's date. Cite a project by its doc_id.

        Args:
            query: Short English keywords from the project's title or topic, such as "water supply".
            country: Tanzania or Kenya.
        """
        return _search(store, api_key, query, country)

    return {"search_project_results": search_project_results}
