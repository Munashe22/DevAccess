"""Rank passages: BM25 keeps the promising ones, then embeddings order them.

BM25 always runs on the English request, because keyword overlap between a Swahili
question and English text is close to zero. The embedding query is what the two
routes compare: the English request, or the original Swahili question. Both routes
therefore rank the same BM25 shortlist, and only the final order can differ.
"""

import math
import re
from collections.abc import Callable

from rank_bm25 import BM25Okapi

from devaccess.retrieval.chunking import Chunk
from devaccess.retrieval.embedder import Embedder
from devaccess.retrieval.passage_cache import PassageCache, encode_for_ranking

PREFILTER_K: int = 50
TOP_K: int = 5

_TOKEN: re.Pattern[str] = re.compile(r"\w+")

# A ranker takes the passages and the English focus, and returns (passage, score) pairs.
Ranker = Callable[[list[Chunk], str], list[tuple[Chunk, float]]]


def _tokens(
    text: str,
) -> list[str]:
    return _TOKEN.findall(text.lower())


def _cosine(
    a: list[float],
    b: list[float],
) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm


def passage_text(
    chunk: Chunk,
) -> str:
    """Text used for ranking: the section heading, then the passage."""
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


def bm25_prefilter(
    chunks: list[Chunk],
    query: str,
    k: int = PREFILTER_K,
) -> list[Chunk]:
    """Keep the k passages that best match the query's keywords.

    Args:
        chunks: Candidate passages.
        query: English keywords.
        k: How many to keep.

    Returns:
        At most k passages, best first. All of them when there are k or fewer.
    """
    if len(chunks) <= k:
        return list(chunks)
    corpus = [_tokens(passage_text(c)) for c in chunks]
    if not any(corpus):
        return list(chunks[:k])
    scores = BM25Okapi(corpus).get_scores(_tokens(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order[:k]]


def rank_chunks(
    chunks: list[Chunk],
    bm25_query: str,
    embed_query: str,
    embedder: Embedder,
    top_k: int = TOP_K,
    prefilter_k: int = PREFILTER_K,
    passage_cache: PassageCache | None = None,
) -> list[tuple[Chunk, float]]:
    """Shortlist passages with BM25, then order them by embedding similarity.

    Args:
        chunks: Candidate passages.
        bm25_query: English keywords for the shortlist.
        embed_query: The query whose embedding orders the shortlist.
        embedder: Turns texts into vectors.
        top_k: How many passages to return.
        prefilter_k: Shortlist size.
        passage_cache: Optional precomputed vectors for the same model revision.

    Returns:
        Up to top_k (passage, cosine similarity) pairs, most similar first.
    """
    if not chunks:
        return []
    shortlist = bm25_prefilter(chunks, bm25_query, prefilter_k)
    passages = [passage_text(c) for c in shortlist]
    vectors = (
        encode_for_ranking(embed_query, passages, embedder, passage_cache)
        if passage_cache
        else embedder.encode([embed_query, *passages])
    )
    query_vector, passage_vectors = vectors[0], vectors[1:]
    scored = [
        (c, _cosine(query_vector, v)) for c, v in zip(shortlist, passage_vectors, strict=True)
    ]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)[:top_k]
