"""Pack the independent numeric snapshot and archived reports into a replay file."""

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from devaccess.tools import data
from devaccess.tools.catalogue_replay import CATALOGUE_VERSION
from devaccess.tools.snapshot import _publish_snapshot
from evals.builders import pull_data
from evals.builders.fetch_report_texts import CATALOGUE

logger = logging.getLogger(__name__)


def _digest(
    raw: bytes,
) -> str:
    return hashlib.sha256(raw).hexdigest()


def _check_numeric_scope(
    numeric: dict[str, Any],
) -> None:
    expected_sdg = {
        f"{series}:{country}" for series in pull_data.SDG_SERIES for country in pull_data.AREA_CODES
    }
    expected_cckp = {
        f"{code}:{var}" for code in pull_data.CCKP_REGIONS for var in pull_data.CCKP_VARIABLES
    }
    if set(numeric["sdg"]) != expected_sdg or set(numeric["cckp"]) != expected_cckp:
        raise ValueError("numeric snapshot does not match the curated SDG and CCKP scopes")
    months = {f"{i:02d}" for i in range(1, 13)}
    if any(set(row["months"]) != months for row in numeric["cckp"].values()):
        raise ValueError("a climate series does not have all 12 months")


def _read_texts(
    records: list[dict[str, Any]],
    directory: Path,
) -> tuple[dict[str, str], dict[str, Any], Counter]:
    index = json.loads((directory / "index.json").read_bytes())
    texts: dict[str, str] = {}
    unavailable: dict[str, Any] = {}
    origins: Counter = Counter()
    urls = {row["text_url"] for row in records if row["text_url"]}
    if set(index) != urls:
        raise ValueError("report index must cover every text URL in the catalogue")
    for url, entry in index.items():
        if error := entry.get("error"):
            if error not in {"HTTP 404", "HTTP 410"}:
                raise ValueError(f"unresolved download failure for {url}: {error}")
            unavailable[url] = {
                "canonical_url": entry["canonical_url"],
                "reason": error,
                "document_ids": sorted({row["id"] for row in records if row["text_url"] == url}),
            }
            continue
        raw = (directory / f"{_digest(url.encode())}.txt").read_bytes()
        if not raw or _digest(raw) != entry["sha256"]:
            raise ValueError(f"report archive does not match the recorded digest for {url}")
        texts[url] = raw.decode("utf-8")
        origins[entry["origin"]] += 1
    return texts, unavailable, origins


def _encode(
    payload: dict[str, Any],
) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _freeze(
    numeric_path: Path,
    catalogue_path: Path,
    reports: Path,
) -> tuple[bytes, dict[str, Any]]:
    numeric_raw = numeric_path.read_bytes()
    documents_raw = catalogue_path.read_bytes()
    numeric = json.loads(numeric_raw)
    _check_numeric_scope(numeric)
    catalogue = json.loads(documents_raw)
    records = [row for row in catalogue if row["id"]]
    texts, unavailable, origins = _read_texts(records, reports)
    series = data._fetch_json(f"{data.SDG_BASE}/Series/List", None, data.SDG_TIMEOUT_S)
    wanted = {record["series"] for record in numeric["sdg"].values()}
    descriptions = {item["code"]: item["description"] for item in series if item["code"] in wanted}
    if set(descriptions) != wanted or not all(descriptions.values()):
        raise ValueError("the UN SDG series list does not describe every archived series")
    payload = {
        "version": CATALOGUE_VERSION,
        "numeric": numeric,
        "series_descriptions": descriptions,
        "documents": records,
        "texts": texts,
        "unavailable_texts": unavailable,
        "optional_tools": {"iati": False},
    }
    raw = gzip.compress(_encode(payload), compresslevel=6, mtime=0)
    manifest = {
        "format": CATALOGUE_VERSION,
        "assembled_at_utc": datetime.now(UTC).isoformat(),
        "gzip_sha256": _digest(raw),
        "gzip_bytes": len(raw),
        "numeric_source_sha256": _digest(numeric_raw),
        "numeric_source_pulled_at_utc": numeric["pulled_at"],
        "sdg_series_descriptions_sha256": _digest(_encode(descriptions)),
        "sdg_series_country_pairs": len(numeric["sdg"]),
        "cckp_geography_variable_pairs": len(numeric["cckp"]),
        "world_bank_catalogue_sha256": _digest(documents_raw),
        "world_bank_catalogue_records": len(records),
        "world_bank_catalogue_placeholders": len(catalogue) - len(records),
        "world_bank_text_origins": dict(origins),
        "world_bank_texts": len(texts),
        "world_bank_unavailable_texts": unavailable,
        "optional_tools": payload["optional_tools"],
    }
    return raw, manifest


def main() -> None:
    """Verify the sources and publish a new gzip snapshot and its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numeric", type=Path, default=pull_data.OUT_PATH)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.manifest.resolve() or args.out.exists() or args.manifest.exists():
        parser.error("choose distinct new paths for the snapshot and manifest")
    raw, manifest = _freeze(args.numeric, args.catalogue, args.reports)
    manifest["archive_file"] = args.out.name
    _publish_snapshot(args.out, raw)
    _publish_snapshot(args.manifest, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    logger.info("Wrote %s (%d bytes) and %s", args.out, len(raw), args.manifest)


if __name__ == "__main__":
    main()
