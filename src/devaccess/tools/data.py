"""Data tools: UN SDG indicators and World Bank climate data for Tanzania and Kenya.

These are the tools the Data Agent calls. Each returns a plain dict and reports failures
as values (an "error" key) so the model can recover. Calls run one at a time and are
cached on disk, because the SDG API is slow (0.5 to 14 s) and times out under load.

The national-total filtering here is written separately from the one in
evals/builders/pull_data.py on purpose. The eval ground truth must not share code with
the system it scores, or a filtering bug would score itself correct.
"""

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx

from devaccess.tools.snapshot import source_response
from devaccess.turn_runtime import remaining_timeout

logger = logging.getLogger(__name__)

CACHE_DIR: Path = Path(os.getenv("DEVACCESS_CACHE_DIR", ".cache/devaccess"))
SDG_BASE: str = "https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg"
CCKP_URL: str = (
    "https://cckpapi.worldbank.org/cckp/v1/"
    "era5-x0.25_climatology_{variable}_climatology_monthly_1991-2020_mean_historical_"
    "era5_x0.25_mean/{code}?_format=json"
)
SDG_TIMEOUT_S: float = 60.0
CCKP_TIMEOUT_S: float = 30.0
MAX_VALUES_RETURNED: int = 12

# name (lowercase) -> geography code, country, region. Only these have climate codes.
PLACES: dict[str, dict[str, str]] = {
    "tanzania": {"code": "TZA", "country": "Tanzania", "region": "national", "area": "834"},
    "kenya": {"code": "KEN", "country": "Kenya", "region": "national", "area": "404"},
    "dodoma": {"code": "TZA.25748359", "country": "Tanzania", "region": "Dodoma", "area": "834"},
}
CLIMATE_VARIABLES: dict[str, str] = {
    "pr": "mean monthly rainfall (mm)",
    "tas": "mean monthly temperature (degrees C)",
}
# Filters that select the national total when a series is split by subgroup
DEFAULT_FILTERS: dict[str, str] = {
    "Location": "ALLAREA",
    "Sex": "BOTHSEX",
    "Quantile": "_T",
    "Age": "ALLAGE",
}
# Dimensions that only identify the data source, not a subgroup
IGNORED_DIMENSIONS: frozenset[str] = frozenset({"Reporting Type"})


def _cache_path(
    url: str,
    params: dict[str, Any] | None,
) -> Path:
    """Return the cache file for one request."""
    key = json.dumps([url, sorted((params or {}).items())])
    return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def _fetch_json(
    url: str,
    params: dict[str, Any] | None,
    timeout_s: float,
) -> Any:
    """GET a URL as JSON, reading and writing the disk cache.

    Raises:
        httpx.HTTPError: If the request fails or times out.
    """

    def fetch() -> Any:
        path = _cache_path(url, params)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        response = httpx.get(
            url, params=params, timeout=remaining_timeout(timeout_s), follow_redirects=True
        )
        response.raise_for_status()
        body = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
        return body

    return source_response("data", url, params, fetch)


def _resolve_place(
    name: str,
) -> dict[str, str] | None:
    """Find a supported place by name, ignoring case and a trailing 'region'."""
    cleaned = re.sub(r"\b(region|mkoa wa)\b", "", name.lower()).strip()
    return PLACES.get(cleaned)


def _supported_places() -> list[str]:
    return sorted(
        place["region"] if place["region"] != "national" else place["country"]
        for place in PLACES.values()
    )


def _dimension_values(
    rows: list[dict],
) -> dict[str, set[str]]:
    """Collect the values each dimension takes across rows."""
    seen: dict[str, set[str]] = {}
    for row in rows:
        for key, value in (row.get("dimensions") or {}).items():
            if key not in IGNORED_DIMENSIONS:
                seen.setdefault(key, set()).add(value)
    return seen


def _select_rows(
    rows: list[dict],
    filters: dict[str, str],
) -> list[dict]:
    """Keep non-missing rows that match every filter whose dimension the series has."""
    kept = []
    for row in rows:
        if row.get("value") in (None, "NaN", ""):
            continue
        dims = row.get("dimensions") or {}
        if all(dims[key] == wanted for key, wanted in filters.items() if key in dims):
            kept.append(row)
    return kept


def _ambiguous_dimensions(
    rows: list[dict],
) -> dict[str, list[str]]:
    """Return dimensions that still vary within a single year after filtering."""
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(int(row["timePeriodStart"]), []).append(row)
    ambiguous: dict[str, set[str]] = {}
    for year_rows in by_year.values():
        if len(year_rows) < 2:
            continue
        for key, values in _dimension_values(year_rows).items():
            if len(values) > 1:
                ambiguous.setdefault(key, set()).update(values)
    return {key: sorted(values) for key, values in ambiguous.items()}


def lookup_place(
    name: str,
) -> dict[str, Any]:
    """Resolve a place name to the geography the data tools use.

    Use this first when the question names a place, to learn the country and whether
    regional climate data exists for it. It returns the country, the region ("national"
    or a region name) and the climate geography code.

    Only Tanzania, Kenya and Dodoma are supported. Other Tanzanian or Kenyan regions
    return an error: say that regional data is not available rather than using the
    national figures as a stand-in.

    Args:
        name: A place name such as "Tanzania", "Kenya" or "Dodoma".

    Returns:
        A dict with found, geography_code, country and region, or an error and the
        list of supported places.
    """
    place = _resolve_place(name)
    if place is None:
        return {
            "found": False,
            "error": f"unsupported place '{name}'",
            "supported": _supported_places(),
        }
    return {
        "found": True,
        "geography_code": place["code"],
        "country": place["country"],
        "region": place["region"],
    }


def search_sdg_series(
    query: str,
    limit: int = 5,
) -> dict[str, Any]:
    """Find UN SDG indicator series codes by English keywords.

    Use this to turn a topic ("maternal mortality", "electricity access") into a series
    code before calling get_sdg_data. Guessing a code is unsafe because a wrong code
    returns no rows instead of an error. Write the query in English, even when the
    question was asked in another language. It returns the best matches with their
    descriptions; read them and choose the one that matches the question.

    It searches indicator names only. It does not tell you which countries have data.

    Args:
        query: English keywords, for example "under-five mortality".
        limit: How many matches to return (default 5).

    Returns:
        A dict with matches (each with code and description), or an error.
    """
    try:
        series = _fetch_json(f"{SDG_BASE}/Series/List", None, SDG_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return {"error": f"series list unavailable: {exc}"}
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]
    scored = []
    for item in series:
        text = (item.get("description") or "").lower()
        score = sum(1 for word in words if word in text)
        if score:
            scored.append((score, item["code"], item["description"]))
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    matches = [{"code": code, "description": desc} for _, code, desc in scored[:limit]]
    return {"query": query, "matches": matches}


def get_sdg_data(
    series_code: str,
    country: str,
    year: int | None = None,
    dimension_filters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Get a UN SDG indicator for Tanzania or Kenya, as national totals by year.

    Use this for development statistics: mortality, poverty, electricity, water,
    education, food security. It keeps national totals (all areas, both sexes, all
    ages) unless you pass dimension_filters. Always report the year with the value,
    because the latest year differs by indicator.

    If a series is split by a subgroup that national totals do not cover, for example
    primary versus secondary education, the result has ambiguous_dimensions listing the
    options. Pick the one the question asks about and call again with
    dimension_filters, for example {"Education level": "PRIMAR"}. Likewise pass
    {"Age": "15-49"} when the question names an age group.

    If gap is true, the data does not exist for that country, or not for the year
    asked. Say so. Do not guess, and do not use another country's figure.

    Args:
        series_code: SDG series code from search_sdg_series, such as "SH_STA_MORT".
        country: "Tanzania" or "Kenya".
        year: A specific year, or None for the latest available.
        dimension_filters: Optional subgroup choices, such as {"Age": "15-49"}.

    Returns:
        A dict with series, description, country, gap, latest, values (recent years),
        years_available, source, and any note or ambiguous_dimensions. Or an error.
    """
    place = _resolve_place(country)
    if place is None or place["region"] != "national":
        return {"error": f"SDG data is national only; use Tanzania or Kenya, got '{country}'"}
    params = {"seriesCode": series_code, "areaCode": place["area"], "pageSize": 2000}
    try:
        body = _fetch_json(f"{SDG_BASE}/Series/Data", params, SDG_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return {"error": f"SDG API failed: {exc}"}
    rows = body.get("data", [])
    base = {
        "series": series_code,
        "country": place["country"],
        "source": f"UN SDG Global Database, series {series_code}",
    }
    archived_filters = body.get("snapshot_filters")
    if archived_filters is not None and any(
        archived_filters.get(key) != value for key, value in (dimension_filters or {}).items()
    ):
        return {**base, "gap": True, "values": [], "note": "subgroup outside frozen SDG scope"}
    if body.get("snapshot_outside_scope"):
        return {**base, "gap": True, "values": [], "note": "series outside frozen SDG scope"}
    if not rows:
        return {**base, "gap": True, "values": [], "note": "no rows; check the series code"}
    if archived_filters is None:
        seen = _dimension_values(rows)
        wanted = {k: v for k, v in DEFAULT_FILTERS.items() if v in seen.get(k, set())}
        wanted.update(dimension_filters or {})
    else:
        wanted = archived_filters
    kept = _select_rows(rows, wanted)
    base["description"] = rows[0].get("seriesDescription")
    base["filters_applied"] = wanted
    if not kept:
        return {
            **base,
            "gap": True,
            "values": [],
            "note": f"no non-missing values for {place['country']}",
        }
    ambiguous = _ambiguous_dimensions(kept)
    if ambiguous:
        return {
            **base,
            "gap": False,
            "ambiguous_dimensions": ambiguous,
            "note": "series is split by these subgroups; call again with dimension_filters",
        }
    values = sorted(
        (
            {
                "year": int(r["timePeriodStart"]),
                "value": float(r["value"]),
                "units": (r.get("attributes") or {}).get("Units"),
            }
            for r in kept
        ),
        key=lambda entry: entry["year"],
    )
    result = {
        **base,
        "gap": False,
        "latest": values[-1],
        "values": values[-MAX_VALUES_RETURNED:],
        "years_available": [v["year"] for v in values],
    }
    if year is None:
        return result
    match = next((v for v in values if v["year"] == year), None)
    if match is None:
        return {
            **result,
            "gap": True,
            "requested_year": year,
            "note": f"no value for {year}; see years_available",
        }
    return {**result, "requested_year": year, "requested_year_value": match}


def get_climate_monthly(
    place: str,
    variable: str = "pr",
) -> dict[str, Any]:
    """Get typical monthly rainfall or temperature for Tanzania, Kenya or Dodoma.

    Use this for questions about seasons, dry months, rainy months or heat. Values are
    1991-2020 averages for each calendar month (key "01" is January), from the World
    Bank Climate Change Knowledge Portal. They describe the typical year, not a
    particular year, and are not forecasts.

    For a dry-season question, read the months from the result and name the ones with
    the lowest rainfall. Dodoma is the only supported region; Dodoma values are not the
    same as the Tanzania average, so use Dodoma when the question names it.

    Args:
        place: "Tanzania", "Kenya" or "Dodoma".
        variable: "pr" for rainfall in mm, or "tas" for temperature in degrees C.

    Returns:
        A dict with months ("01" to "12"), label, period, geography_code, region,
        source, or an error.
    """
    resolved = _resolve_place(place)
    if resolved is None:
        return {"error": f"unsupported place '{place}'", "supported": _supported_places()}
    if variable not in CLIMATE_VARIABLES:
        return {"error": f"variable must be one of {sorted(CLIMATE_VARIABLES)}"}
    url = CCKP_URL.format(variable=variable, code=resolved["code"])
    try:
        body = _fetch_json(url, None, CCKP_TIMEOUT_S)
        raw = body["data"][resolved["code"]]
    except (httpx.HTTPError, KeyError) as exc:
        return {"error": f"climate API failed: {exc}"}
    return {
        "geography_code": resolved["code"],
        "country": resolved["country"],
        "region": resolved["region"],
        "variable": variable,
        "label": CLIMATE_VARIABLES[variable],
        "period": "1991-2020 average",
        "months": {key[5:]: value for key, value in raw.items()},
        "source": "World Bank Climate Change Knowledge Portal (ERA5, 1991-2020 climatology)",
    }
