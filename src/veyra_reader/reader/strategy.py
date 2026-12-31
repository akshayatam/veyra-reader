"""Retrieval strategy selection for Veyra."""

import logging
from pathlib import Path
from typing import Literal, Protocol

from veyra_reader.llm.embeddings import OllamaEmbeddings
from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import Document, Segment
from veyra_reader.reader.embedding_cache import EmbeddingCache
from veyra_reader.reader.retrieval import BM25Retriever


logger = logging.getLogger(__name__)

RetrievalMode = Literal["bm25", "dense", "auto"]


class Retriever(Protocol):
    """Shared ranked-retrieval interface."""

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        ...


DEFAULT_CACHE_DIR = (
    Path.home()
    / ".cache"
    / "veyra-reader"
    / "embeddings"
)


def create_retriever(
    document: Document,
    *,
    mode: RetrievalMode = "bm25",
    cache_dir: Path | None = None,
    embedding_model: str = "embeddinggemma",
) -> Retriever:
    """Build a retriever for one document.

    bm25:
        Use the existing dependency-free lexical retriever.

    dense:
        Require a working embedding service. Errors propagate.

    auto:
        Prefer dense retrieval; use BM25 if dense
        initialization fails.
    """
    if mode not in ("bm25", "dense", "auto"):
        raise ValueError(
            f"Unsupported retrieval mode: {mode}"
        )

    if mode == "bm25":
        return BM25Retriever(document)

    def build_dense() -> DenseRetriever:
        embedder = OllamaEmbeddings(
            model=embedding_model,
        )

        cache = EmbeddingCache(
            cache_dir or DEFAULT_CACHE_DIR
        )

        return DenseRetriever(
            document,
            embedder,
            batch_size=32,
            include_section=True,
            cache=cache,
            cache_model=f"ollama:{embedding_model}",
        )

    if mode == "dense":
        return build_dense()

    try:
        dense = build_dense()
        return FallbackRetriever(
            primary=dense,
            fallback=BM25Retriever(document),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Dense retrieval initialization failed; "
            "falling back to BM25: %s",
            exc,
        )
        return BM25Retriever(document)



class FallbackRetriever:
    """Try primary retrieval and fall back on service failure."""

    def __init__(
        self,
        primary: Retriever,
        fallback: Retriever,
    ) -> None:
        self.primary = primary
        self.fallback = fallback

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        try:
            return self.primary.search(
                query,
                limit=limit,
            )
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "Primary retrieval failed; "
                "using BM25 fallback: %s",
                exc,
            )
            return self.fallback.search(
                query,
                limit=limit,
            )
