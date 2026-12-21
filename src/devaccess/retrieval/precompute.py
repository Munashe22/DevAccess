"""Precompute passage vectors from local World Bank report texts."""

import argparse
import logging
from collections.abc import Iterable
from itertools import batched
from pathlib import Path

from devaccess.retrieval.chunking import chunk_document
from devaccess.retrieval.embedder import EMBED_BATCH_SIZE, get_default_embedder
from devaccess.retrieval.passage_cache import PassageCache, configured_passage_cache
from devaccess.retrieval.ranking import passage_text
from devaccess.tools.documents import MAX_TEXT_CHARS

logger = logging.getLogger(__name__)


def _report_passages(
    paths: Iterable[Path],
) -> Iterable[str]:
    for path in paths:
        text = path.read_text(encoding="utf-8")[:MAX_TEXT_CHARS]
        yield from (passage_text(chunk) for chunk in chunk_document(path.stem, text))


def _precompute(
    paths: list[Path],
    cache: PassageCache,
) -> int:
    total = 0
    for batch in batched(_report_passages(paths), EMBED_BATCH_SIZE):
        passages = list(dict.fromkeys(batch))
        cached = cache.lookup(passages)
        missing = [text for text in passages if text not in cached]
        if missing:
            vectors = get_default_embedder().encode(missing)
            cache.write(dict(zip(missing, vectors, strict=True)))
            total += len(missing)
    return total


def main() -> None:
    """Write the missing vectors for one or more local report texts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    cache = configured_passage_cache(args.cache)
    if cache is None:
        parser.error("set DEVACCESS_EMBED_REVISION to the pinned embedding model revision")
    if any(path.resolve() == args.cache.resolve() for path in args.reports):
        parser.error("use a different file for the vector cache")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    logger.info("Stored %d new passage vectors in %s", _precompute(args.reports, cache), args.cache)


if __name__ == "__main__":
    main()
