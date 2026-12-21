"""Read a versioned cache of vectors precomputed from report passages."""

import hashlib
import json
import logging
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from devaccess.retrieval.embedder import DEFAULT_EMBED_MODEL, Embedder
from devaccess.turn_runtime import measure, remaining_timeout

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PassageCache:
    """Offline passage vectors keyed by model revision and exact ranking text."""

    path: Path
    model: str
    revision: str

    def _key(
        self,
        text: str,
    ) -> str:
        identity = json.dumps([self.model, self.revision, text], ensure_ascii=False)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def lookup(
        self,
        passages: list[str],
    ) -> dict[str, list[float]]:
        """Read available vectors, leaving misses to the online ranker."""
        if not passages or not self.path.is_file():
            return {}
        by_key = {self._key(text): text for text in passages}
        placeholders = ", ".join("?" for _ in by_key)
        timeout = remaining_timeout(0.2)
        uri = self.path.resolve().as_uri() + "?mode=ro"
        try:
            with (
                measure("passage_cache_read_s"),
                closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db,
            ):
                rows = db.execute(
                    f"SELECT key, vector FROM passage_vectors WHERE key IN ({placeholders})",
                    tuple(by_key),
                )
                return {by_key[key]: json.loads(vector) for key, vector in rows}
        except (OSError, sqlite3.Error, ValueError):
            logger.warning("Could not read passage vectors from %s", self.path)
            return {}

    def write(
        self,
        passages: dict[str, list[float]],
    ) -> None:
        """Publish a batch of precomputed vectors in one transaction."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS passage_vectors (key TEXT PRIMARY KEY, vector TEXT)"
            )
            db.executemany(
                "INSERT OR REPLACE INTO passage_vectors (key, vector) VALUES (?, ?)",
                (
                    (self._key(text), json.dumps(vector, allow_nan=False))
                    for text, vector in passages.items()
                ),
            )


def configured_passage_cache(
    path: Path | None = None,
) -> PassageCache | None:
    """Resolve the optional cache and its pinned embedding revision."""
    location = path or os.getenv("DEVACCESS_PASSAGE_VECTORS")
    revision = os.getenv("DEVACCESS_EMBED_REVISION")
    if not location or not revision:
        return None
    model = os.getenv("DEVACCESS_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    return PassageCache(Path(location), model, revision)


def encode_for_ranking(
    query: str,
    passages: list[str],
    embedder: Embedder,
    cache: PassageCache,
) -> list[list[float]]:
    """Use precomputed passage vectors and encode the query and cache misses."""
    cached = cache.lookup(passages)
    missing = list(dict.fromkeys(text for text in passages if text not in cached))
    query_vector, *new_vectors = embedder.encode([query, *missing])
    dimension = len(query_vector)
    if any(
        not isinstance(vector, list)
        or len(vector) != dimension
        or any(not isinstance(value, int | float) or not math.isfinite(value) for value in vector)
        for vector in cached.values()
    ):
        return embedder.encode([query, *passages])
    cached.update(zip(missing, new_vectors, strict=True))
    return [query_vector, *(cached[text] for text in passages)]
