from collections import defaultdict
from typing import Protocol

from veyra_reader.reader.document import Segment


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        ...


class HybridRetriever:
    """Fuse lexical and dense rankings using RRF."""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        *,
        rrf_k: int = 60,
        rank_window: int = 50,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")

        if rank_window < 1:
            raise ValueError(
                "rank_window must be positive"
            )

        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k
        self.rank_window = rank_window

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit < 1:
            raise ValueError("Limit must be positive")

        if limit > self.rank_window:
            raise ValueError(
                "Limit cannot exceed rank_window"
            )

        lexical_results = self.lexical.search(
            query,
            limit=self.rank_window,
        )

        dense_results = self.dense.search(
            query,
            limit=self.rank_window,
        )

        scores: dict[int, float] = defaultdict(float)
        segments: dict[int, Segment] = {}

        for results in (
            lexical_results,
            dense_results,
        ):
            seen_in_list: set[int] = set()

            for rank, (segment, _score) in enumerate(
                results,
                start=1,
            ):
                if segment.index in seen_in_list:
                    raise ValueError(
                        "Duplicate segment in a ranking"
                    )

                seen_in_list.add(segment.index)

                existing = segments.get(segment.index)

                if (
                    existing is not None
                    and existing != segment
                ):
                    raise ValueError(
                        "Conflicting segment identities"
                    )

                segments[segment.index] = segment

                scores[segment.index] += (
                    1.0 / (self.rrf_k + rank)
                )

        ranked_indices = sorted(
            scores,
            key=lambda index: (
                -scores[index],
                index,
            ),
        )

        return [
            (segments[index], scores[index])
            for index in ranked_indices[:limit]
        ]
