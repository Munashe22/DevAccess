"""Pull ground-truth values from the UN SDG and World Bank climate APIs.

Run it:
    uv run python -m evals.builders.pull_data

Writes evals/dataset/source/data_snapshot.json. Every data-based eval item cites a
key in this file, so the expected value is whatever the API returned on the pull
date, not a number typed by hand. Calls run one at a time because the SDG API
times out under parallel load.
"""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

SDG_URL: str = "https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data"
CCKP_URL: str = (
    "https://cckpapi.worldbank.org/cckp/v1/"
    "era5-x0.25_climatology_{var}_climatology_monthly_1991-2020_mean_historical_"
    "era5_x0.25_mean/{code}?_format=json"
)
OUT_PATH: Path = Path("evals/dataset/source/data_snapshot.json")
AREA_CODES: dict[str, str] = {"Tanzania": "834", "Kenya": "404"}
DEFAULT_FILTERS: dict[str, str] = {
    "Location": "ALLAREA",
    "Sex": "BOTHSEX",
    "Quantile": "_T",
    "Age": "ALLAGE",
}

# series code -> (domain, short label, extra dimension filters)
SDG_SERIES: dict[str, tuple[str, str, dict[str, str]]] = {
    "SH_STA_MORT": ("health", "maternal mortality ratio", {}),
    "SH_DYN_MORT": ("health", "under-5 mortality rate", {}),
    "SH_ACS_DTP3": ("health", "DTP3 immunization coverage", {}),
    "SH_HIV_INCD": ("health", "new HIV infections, ages 15-49", {"Age": "15-49"}),
    "SH_STA_BRTC": ("health", "births attended by skilled staff", {}),
    "SI_POV_DAY1": ("poverty", "below international poverty line", {}),
    "SI_POV_NAHC": ("poverty", "below national poverty line", {}),
    "SI_COV_SOCAST": ("poverty", "social assistance coverage", {}),
    "SH_H2O_SAFE": ("infrastructure", "safely managed drinking water", {}),
    "SP_ACS_BSRVH2O": ("infrastructure", "basic drinking water", {}),
    "SH_SAN_SAFE": ("infrastructure", "safely managed sanitation", {}),
    "EG_ACS_ELEC": ("infrastructure", "access to electricity", {}),
    "EG_FEC_RNEW": ("infrastructure", "renewable share of final energy", {}),
    "SE_TOT_CPLR": (
        "education",
        "primary completion rate",
        {"Education level": "PRIMAR"},
    ),
    "SE_ADT_EDUCTRN": ("education", "adults in education or training", {}),
    "SE_PRE_PARTN": ("education", "pre-primary participation", {}),
    "AG_PRD_FIESMS": ("agriculture", "moderate or severe food insecurity", {}),
    "SN_ITK_DEFC": ("agriculture", "prevalence of undernourishment", {}),
}
# a series may return nothing for a country; those rows are kept as known gaps
CCKP_REGIONS: dict[str, tuple[str, str]] = {
    "TZA": ("Tanzania", "national"),
    "KEN": ("Kenya", "national"),
    "TZA.25748359": ("Tanzania", "Dodoma"),
}
CCKP_VARIABLES: dict[str, str] = {
    "pr": "mean monthly rainfall (mm)",
    "tas": "mean monthly temperature (C)",
}


def _keep(
    row: dict,
    filters: dict[str, str],
) -> bool:
    """Say whether an SDG row matches the filters that apply to this series."""
    dims = row.get("dimensions") or {}
    return all(dims[key] == wanted for key, wanted in filters.items() if key in dims)


def _applicable(
    rows: list[dict],
    filters: dict[str, str],
) -> dict[str, str]:
    """Drop filters whose value never occurs in the rows (e.g. Sex on maternal mortality)."""
    seen: dict[str, set[str]] = {}
    for row in rows:
        for key, value in (row.get("dimensions") or {}).items():
            seen.setdefault(key, set()).add(value)
    return {key: value for key, value in filters.items() if value in seen.get(key, set())}


def _pull_sdg(
    client: httpx.Client,
    series: str,
    country: str,
    extra: dict[str, str],
) -> dict:
    """Fetch one series for one country and reduce it to national totals."""
    params = {"seriesCode": series, "areaCode": AREA_CODES[country], "pageSize": 2000}
    response = client.get(SDG_URL, params=params, timeout=90.0)
    response.raise_for_status()
    body = response.json()
    filters = _applicable(body.get("data", []), {**DEFAULT_FILTERS, **extra})
    by_year: dict[int, dict] = {}
    for row in body.get("data", []):
        if row.get("value") in (None, "NaN", "") or not _keep(row, filters):
            continue
        by_year[int(row["timePeriodStart"])] = {
            "year": int(row["timePeriodStart"]),
            "value": float(row["value"]),
            "units": (row.get("attributes") or {}).get("Units"),
        }
    values = [by_year[y] for y in sorted(by_year)]
    return {
        "series": series,
        "country": country,
        "filters": filters,
        "n_rows_returned": len(body.get("data", [])),
        "values": values,
        "gap": not values,
    }


def _pull_cckp(
    client: httpx.Client,
    code: str,
    var: str,
) -> dict[str, float]:
    """Fetch 1991-2020 monthly climatology for one geography."""
    response = client.get(CCKP_URL.format(var=var, code=code), timeout=60.0)
    response.raise_for_status()
    data = response.json()["data"][code]
    return {key[5:]: value for key, value in data.items()}


def main() -> None:
    """Pull every spec and write the snapshot."""
    parser = argparse.ArgumentParser(description="Pull eval ground-truth data.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output file")
    args = parser.parse_args()

    snapshot: dict = {"pulled_at": datetime.now(UTC).isoformat(), "sdg": {}, "cckp": {}}
    with httpx.Client() as client:
        for series, (domain, label, extra) in SDG_SERIES.items():
            for country in AREA_CODES:
                record = _pull_sdg(client, series, country, extra)
                record.update({"domain": domain, "label": label})
                snapshot["sdg"][f"{series}:{country}"] = record
                logger.info(f"{series} {country}: {len(record['values'])} values")
        for code, (country, region) in CCKP_REGIONS.items():
            for var, label in CCKP_VARIABLES.items():
                months = _pull_cckp(client, code, var)
                snapshot["cckp"][f"{code}:{var}"] = {
                    "code": code,
                    "country": country,
                    "region": region,
                    "variable": var,
                    "label": label,
                    "period": "1991-2020 average",
                    "months": months,
                }
                logger.info(f"cckp {code} {var}: {len(months)} months")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
