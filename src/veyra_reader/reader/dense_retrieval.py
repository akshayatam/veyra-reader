import numpy as np

from veyra_reader.llm.embeddings import EmbeddingModel
from veyra_reader.reader.document import Document, Segment


class DenseRetriever:
    """In-memory cosine-similarity document retriever."""

    def __init__(
        self,
        document: Document,
        embedder: EmbeddingModel,
        *,
        batch_size: int = 32,
        include_section: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.document = document
        self.embedder = embedder
        self.include_section = include_section

        active_section = ""
        texts = []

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

        batches = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batches.append(embedder.embed(batch))

        self.vectors = np.vstack(batches)

        if self.vectors.shape[0] != len(document.segments):
            raise ValueError("Embedding count mismatch")

        norms = np.linalg.norm(
            self.vectors, axis=1, keepdims=True
        )

        if np.any(norms == 0):
            raise ValueError("Zero document embedding")

        self.vectors = self.vectors / norms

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

        if query_vector.shape[0] != self.vectors.shape[1]:
            raise ValueError("Embedding dimension mismatch")

        scores = self.vectors @ query_vector

        ranked = np.argsort(-scores, kind="stable")

        return [
            (
                self.document.segments[int(index)],
                float(scores[index]),
            )
            for index in ranked[:limit]
        ]
