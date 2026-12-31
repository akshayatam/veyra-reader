"""Dense document retrieval using cosine similarity."""

import numpy as np

from veyra_reader.llm.embeddings import EmbeddingModel
from veyra_reader.reader.document import Document, Segment
from veyra_reader.reader.embedding_cache import EmbeddingCache


class DenseRetriever:
    """In-memory dense retriever with optional disk cache."""

    def __init__(
        self,
        document: Document,
        embedder: EmbeddingModel,
        *,
        batch_size: int = 32,
        include_section: bool = True,
        cache: EmbeddingCache | None = None,
        cache_model: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        if cache is not None and not cache_model:
            raise ValueError(
                "cache_model is required when using a cache"
            )

        self.document = document
        self.embedder = embedder
        self.include_section = include_section
        self.cache_hit = False

        active_section = ""
        texts: list[str] = []

        for segment in document.segments:
            if segment.kind == "heading":
                active_section = segment.text
                texts.append(segment.text)
            elif include_section and active_section:
                texts.append(
                    f"{active_section}\n{segment.text}"
                )
            else:
                texts.append(segment.text)

        vectors = None

        if cache is not None:
            assert cache_model is not None

            vectors = cache.load(
                document,
                model=cache_model,
                include_section=include_section,
                texts=texts,
            )

            self.cache_hit = vectors is not None

        if vectors is None:
            batches = []

            for start in range(
                0, len(texts), batch_size
            ):
                batch = texts[
                    start : start + batch_size
                ]

                batches.append(
                    embedder.embed(batch)
                )

            vectors = np.vstack(batches)

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(document.segments)
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise ValueError(
                "Invalid document embedding matrix"
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

        if (
            not np.isfinite(norms).all()
            or np.any(norms == 0)
        ):
            raise ValueError("Invalid embedding norms")

        self.vectors = (
            vectors / norms
        ).astype(np.float32)

        # Only save freshly generated embeddings.
        if cache is not None and not self.cache_hit:
            assert cache_model is not None

            cache.save(
                document,
                model=cache_model,
                include_section=include_section,
                texts=texts,
                vectors=self.vectors,
            )

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit < 1:
            raise ValueError("Search limit must be positive")

        query_vector = self.embedder.embed([query])[0]

        if (
            query_vector.ndim != 1
            or query_vector.shape[0] != self.vectors.shape[1]
            or not np.isfinite(query_vector).all()
        ):
            raise ValueError("Invalid query embedding")

        norm = np.linalg.norm(query_vector)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid query embedding norm")

        normalized_query = query_vector / norm

        scores = self.vectors @ normalized_query

        ranked = np.argsort(
            -scores,
            kind="stable",
        )

        return [
            (
                self.document.segments[int(index)],
                float(scores[index]),
            )
            for index in ranked[:limit]
        ]
