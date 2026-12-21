"""Tests for BM25 pre-filtering and embedding ranking. The embedder is a keyword stub."""

from pathlib import Path

from devaccess.retrieval.chunking import Chunk
from devaccess.retrieval.passage_cache import PassageCache
from devaccess.retrieval.ranking import _cosine, bm25_prefilter, passage_text, rank_chunks
from tests.stubs import KeywordEmbedder


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk("d", i, "", t) for i, t in enumerate(texts)]


def test_rank_orders_by_similarity_to_the_embedding_query():
    chunks = _chunks("school fees rose", "irrigation lessons were clear", "irrigation canals")
    ranked = rank_chunks(
        chunks,
        bm25_query="irrigation lessons",
        embed_query="lessons",
        embedder=KeywordEmbedder(),
        top_k=2,
    )
    assert ranked[0][0].index == 1
    assert len(ranked) == 2


def test_embedding_query_not_bm25_query_decides_the_order():
    chunks = _chunks("irrigation canals", "umwagiliaji na irrigation")
    ranked = rank_chunks(
        chunks,
        bm25_query="irrigation",
        embed_query="umwagiliaji",
        embedder=KeywordEmbedder(),
    )
    assert ranked[0][0].index == 1


def test_prefilter_keeps_keyword_matches():
    chunks = _chunks(*(["unrelated text"] * 10 + ["irrigation scheme"]))
    kept = bm25_prefilter(chunks, "irrigation", k=3)
    assert len(kept) == 3
    assert any(c.text == "irrigation scheme" for c in kept)


def test_prefilter_keeps_everything_when_there_are_few_chunks():
    chunks = _chunks("a b c", "d e f")
    assert bm25_prefilter(chunks, "x", k=50) == chunks


def test_no_chunks_ranks_to_nothing():
    assert rank_chunks([], "q", "q", KeywordEmbedder()) == []


def test_cosine_of_a_zero_vector_is_zero():
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_section_heading_helps_the_embedding_rank():
    chunks = [
        Chunk("d", 0, "", "canals were built"),
        Chunk("d", 1, "LESSONS LEARNED", "canals were built"),
    ]
    ranked = rank_chunks(chunks, "canals", "lessons", KeywordEmbedder())
    assert ranked[0][0].index == 1


def test_prefilter_without_any_query_match_in_tokens_does_not_crash():
    chunks = [Chunk("d", i, "", "") for i in range(5)]
    assert bm25_prefilter(chunks, "irrigation", k=2) == chunks[:2]


def test_rank_uses_pinned_passage_vectors_and_handles_misses(tmp_path: Path) -> None:
    chunks = _chunks("school fees rose", "irrigation lessons were clear", "irrigation canals")
    cache_path = tmp_path / "passages.sqlite"
    cache = PassageCache(cache_path, "fixture", "v1")
    seen: list[list[str]] = []

    class Encoder(KeywordEmbedder):
        def encode(self, texts: list[str]) -> list[list[float]]:
            seen.append(texts)
            return super().encode(texts)

    base = KeywordEmbedder()
    cached_text = passage_text(chunks[1])
    cache.write({cached_text: base.encode([cached_text])[0]})
    expected = rank_chunks(chunks, "irrigation", "lessons", base)
    assert rank_chunks(chunks, "irrigation", "lessons", Encoder(), passage_cache=cache) == expected
    assert seen[0] == ["lessons", passage_text(chunks[0]), passage_text(chunks[2])]

    upgraded = PassageCache(cache_path, "fixture", "v2")
    ranked = rank_chunks(chunks, "irrigation", "lessons", Encoder(), passage_cache=upgraded)
    assert ranked == expected
    assert seen[1] == ["lessons", *(passage_text(chunk) for chunk in chunks)]

    cache.write({cached_text: [1.0]})
    assert rank_chunks(chunks, "irrigation", "lessons", Encoder(), passage_cache=cache) == expected
    assert seen[-1] == seen[1]
