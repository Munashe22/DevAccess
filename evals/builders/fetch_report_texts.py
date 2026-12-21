"""Archive the public report texts listed in the evaluation source catalogue."""

import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from devaccess.tools.documents import MAX_TEXT_CHARS, _cache_file

logger = logging.getLogger(__name__)
CATALOGUE = Path("evals/dataset/source/documents.json")


def _official_text_url(
    url: str,
) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.netloc != "documents.worldbank.org"
        or not parsed.path.startswith("/curated/en/")
        or "/text/" not in parsed.path
        or not parsed.path.endswith(".txt")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"unexpected World Bank catalogue text URL: {url}")
    path = parsed.path.replace("/text/", "/txt/", 1)
    return f"https://documents1.worldbank.org{path}"


def _report_bytes(
    text: str,
) -> bytes:
    beginning = text.lstrip("\ufeff \t\r\n").lower()
    if not beginning or beginning.startswith(("<!doctype", "<html", "%pdf")):
        raise ValueError("report response is empty or is not plain text")
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def _download(
    client: httpx.Client,
    canonical_url: str,
) -> tuple[bytes | None, str]:
    error = ""
    for attempt in range(3):
        try:
            response = client.get(canonical_url)
            response.raise_for_status()
            if not response.headers.get("content-type", "").lower().startswith("text/plain"):
                raise ValueError("World Bank response was not served as plain text")
            return _report_bytes(response.text), "World Bank HTTPS"
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            error = f"HTTP {code}"
            if code in (404, 410):
                return None, error
        except (httpx.RequestError, ValueError) as exc:
            error = str(exc)
        if attempt < 2:
            time.sleep(2**attempt)
    return None, error


def _archive_text(
    url: str,
    *,
    directory: Path,
    client: httpx.Client,
) -> tuple[str, dict[str, Any]]:
    destination = directory / f"{hashlib.sha256(url.encode()).hexdigest()}.txt"
    canonical_url = _official_text_url(url)
    cache_path = _cache_file("text", url, ".txt")
    if destination.exists():
        raw = _report_bytes(destination.read_text(encoding="utf-8"))
        origin = "existing report archive"
    else:
        cached = cache_path.read_text(encoding="utf-8") if cache_path.is_file() else ""
        if cached and len(cached) < MAX_TEXT_CHARS:
            raw, origin = _report_bytes(cached), "existing World Bank tool cache"
        else:
            raw, origin = _download(client, canonical_url)
        if raw is not None:
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(destination)
    result: dict[str, Any] = {"canonical_url": canonical_url}
    if raw is None:
        return url, result | {"error": origin}
    return url, result | {
        "file": destination.name,
        "origin": origin,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    """Download each distinct catalogue URL with bounded concurrency and save an index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    catalogue = json.loads(args.catalogue.read_bytes())
    urls = sorted({row["text_url"] for row in catalogue if row["id"] and row["text_url"]})
    args.directory.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=35) as client, ThreadPoolExecutor(args.workers) as pool:
        fetch = partial(_archive_text, directory=args.directory, client=client)
        index = dict(pool.map(fetch, urls))
    (args.directory / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    failures = {url: row["error"] for url, row in index.items() if "error" in row}
    logger.info(
        "Archived %d of %d report URLs in %s",
        len(index) - len(failures),
        len(index),
        args.directory,
    )
    for url, reason in failures.items():
        logger.warning("%s: %s", url, reason)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
