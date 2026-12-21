"""Pull a catalogue of World Bank completion reports and reviews for the eval set.

Run it:
    uv run python -m evals.builders.pull_documents

Writes evals/dataset/source/documents.json: one record per document with its ID,
title, date, type, text URL and abstract. Question writers read this catalogue so
every document-based question is written against a document that exists.
"""

import argparse
import json
import logging
from pathlib import Path

import httpx

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

API_URL: str = "https://search.worldbank.org/api/v3/wds"
OUT_PATH: Path = Path("evals/dataset/source/documents.json")
COUNTRIES: dict[str, str] = {"Tanzania": "TZ", "Kenya": "KE"}
DOC_TYPES: list[str] = [
    "Implementation Completion and Results Report",
    "Implementation Completion Report Review",
]
DOMAIN_QUERIES: dict[str, list[str]] = {
    "agriculture": ["agriculture", "irrigation"],
    "health": ["health"],
    "education": ["education"],
    "infrastructure": ["water", "sanitation", "electricity", "roads"],
    "poverty": ["poverty", "social protection"],
}
FIELDS: str = "id,docty,display_title,docdt,txturl,pdfurl,abstracts,projectid,projn,count"
ROWS: int = 40


def _search(
    client: httpx.Client,
    query: str,
    country_code: str,
    doc_type: str,
) -> list[dict]:
    """Search the Documents API once.

    Args:
        client: HTTP client.
        query: English keywords.
        country_code: Two-letter country code.
        doc_type: Exact document type name.

    Returns:
        The document records returned.
    """
    params = {
        "format": "json",
        "qterm": query,
        "countrycode_exact": country_code,
        "docty_exact": doc_type,
        "rows": ROWS,
        "fl": FIELDS,
    }
    response = client.get(API_URL, params=params, timeout=60.0, follow_redirects=True)
    response.raise_for_status()
    return list(response.json().get("documents", {}).values())


def _clean(
    doc: dict,
    country: str,
    domain: str,
) -> dict:
    """Reduce an API record to the fields the eval set needs."""
    abstract = (doc.get("abstracts") or {}).get("cdata!", "")
    return {
        "id": doc.get("id"),
        "doc_type": doc.get("docty"),
        "title": doc.get("display_title"),
        "date": doc.get("docdt"),
        "project_id": doc.get("projectid"),
        "text_url": doc.get("txturl"),
        "country": country,
        "domain": domain,
        "abstract": abstract,
    }


def main() -> None:
    """Pull the catalogue and write it to disk."""
    parser = argparse.ArgumentParser(description="Pull the World Bank document catalogue.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output file")
    args = parser.parse_args()

    records: dict[str, dict] = {}
    with httpx.Client() as client:
        for country, code in COUNTRIES.items():
            for domain, queries in DOMAIN_QUERIES.items():
                for query in queries:
                    for doc_type in DOC_TYPES:
                        docs = _search(client, query, code, doc_type)
                        logger.info(f"{country} {query} {doc_type}: {len(docs)}")
                        for doc in docs:
                            key = f"{doc.get('id')}:{country}"
                            records.setdefault(key, _clean(doc, country, domain))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(list(records.values()), indent=1), encoding="utf-8")
    logger.info(f"wrote {len(records)} documents to {args.out}")


if __name__ == "__main__":
    main()
