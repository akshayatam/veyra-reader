import math
import re
from collections import Counter
from dataclasses import replace

from veyra_reader.reader.context import (
    ReadingContext,
    build_reading_context,
)
from veyra_reader.reader.document import Document, Segment

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.casefold())
    return [word for word in words if word not in STOPWORDS]


from typing import Protocol


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        ...

class BM25Retriever:
    """Dependency-free BM25 retriever with optional section context."""

    def __init__(
        self,
        document: Document,
        *,
        include_section: bool = False,
    ) -> None:
        self.document = document
        self.include_section = include_section

        active_section = ""
        searchable_texts = []

        for segment in document.segments:
            if segment.kind == "heading":
                active_section = segment.text
                searchable_texts.append(segment.text)
            elif include_section and active_section:
                searchable_texts.append(
                    f"{active_section} {segment.text}"
                )
            else:
                searchable_texts.append(segment.text)

        self.tokens = [
            tokenize(text)
            for text in searchable_texts
        ]

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokens
        ]

        self.lengths = [
            len(tokens)
            for tokens in self.tokens
        ]

        self.average_length = (
            sum(self.lengths) / len(self.lengths)
            if self.lengths
            else 1.0
        )

        document_frequency = Counter()

        for tokens in self.tokens:
            document_frequency.update(set(tokens))

        count = len(self.tokens)

        self.idf = {
            term: math.log(
                1 + (count - frequency + 0.5)
                / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[Segment, float]]:
        if limit < 1:
            raise ValueError("Search limit must be positive")

        query_terms = set(tokenize(query))
        scores = []

        k1 = 1.5
        b = 0.75

        for index, frequencies in enumerate(
            self.term_frequencies
        ):
            score = 0.0
            length = self.lengths[index]

            normalization = (
                k1
                * (
                    1 - b
                    + b * length / max(self.average_length, 1)
                )
            )

            for term in query_terms:
                frequency = frequencies.get(term, 0)

                if frequency == 0:
                    continue

                score += (
                    self.idf.get(term, 0)
                    * frequency
                    * (k1 + 1)
                    / (frequency + normalization)
                )

            if score > 0:
                scores.append(
                    (self.document.segments[index], score)
                )

        scores.sort(
            key=lambda result: (
                -result[1],
                result[0].index,
            )
        )

        return scores[:limit]



def retrieve_reading_context(
    document: Document,
    current_index: int,
    question: str,
    *,
    max_segments: int = 8,
    max_chars: int = 6000,
    retriever: Retriever | None = None
) -> ReadingContext:
    """Combine current position with relevant document segments."""
    if max_segments < 1 or max_chars < 1:
        raise ValueError("Context budgets must be positive")

    base = build_reading_context(
        document,
        current_index,
        before=0,
        after=0,
    )

    current = document.segments[current_index]

    if len(current.text) > max_chars:
        raise ValueError("Current segment exceeds the context budget")

    selected = {current.index: current}
    used_chars = len(current.text)

    if retriever is None:
        retriever = BM25Retriever(document)

    for segment, _score in retriever.search(
        question,
        limit=max_segments * 3,
    ):
        if segment.index in selected:
            continue

        if len(selected) >= max_segments:
            break

        if used_chars + len(segment.text) > max_chars:
            continue

        selected[segment.index] = segment
        used_chars += len(segment.text)

    ordered = tuple(selected[index] for index in sorted(selected))

    return replace(base, segments=ordered)
