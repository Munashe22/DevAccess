"""Text embedders. The default is BGE-M3, a free multilingual model run locally.

BGE-M3 maps Swahili and English text into one vector space, which is what lets the
Swahili route rank English passages with the original question. The model (about
2.3 GB) downloads to the Hugging Face cache on first use, outside the repository.
It needs the `retrieval` dependency group: `uv sync --all-extras --group retrieval`.
"""

import logging
import os
from functools import lru_cache
from typing import Protocol

logger = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL: str = "BAAI/bge-m3"
EMBED_BATCH_SIZE: int = 16


class Embedder(Protocol):
    """Anything that turns texts into vectors."""

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Return one vector per text."""
        ...


class SentenceTransformerEmbedder:
    """Embeds with a sentence-transformers model, normalised for cosine similarity."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self._batch_size = (
            batch_size
            if batch_size is not None
            else int(os.getenv("DEVACCESS_EMBED_BATCH_SIZE", EMBED_BATCH_SIZE))
        )
        if self._batch_size < 1:
            raise ValueError("embedding batch size must be positive")
        # Imported here: torch takes seconds to import, and tests never need it.
        from sentence_transformers import SentenceTransformer

        name = model_name or os.getenv("DEVACCESS_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        logger.info(f"loading embedding model {name}")
        self._model = SentenceTransformer(
            name,
            device=device or os.getenv("DEVACCESS_EMBED_DEVICE"),
            revision=os.getenv("DEVACCESS_EMBED_REVISION"),
        )

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Return one normalised vector per text."""
        vectors = self._model.encode(texts, batch_size=self._batch_size, normalize_embeddings=True)
        return vectors.tolist()


@lru_cache(maxsize=1)
def get_default_embedder() -> Embedder:
    """Return the process-wide default embedder, loading it on first use."""
    return SentenceTransformerEmbedder()
