from unittest.mock import patch

import pytest

from veyra_reader.reader.document import load_document
from veyra_reader.reader.retrieval import BM25Retriever
from veyra_reader.reader.strategy import (
    FallbackRetriever,
    create_retriever,
)


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "article.md"
    path.write_text(
        "## Speech Recognition\n\n"
        "Speech recognition converts audio into text.",
        encoding="utf-8",
    )
    return load_document(path)


class FakeRetriever:
    def __init__(self, result=None, error=None):
        self.result = result or []
        self.error = error
        self.calls = 0

    def search(self, query, *, limit=5):
        self.calls += 1

        if self.error is not None:
            raise self.error

        return self.result[:limit]


def test_bm25_strategy_remains_available(document):
    retriever = create_retriever(
        document,
        mode="bm25",
    )
    assert isinstance(retriever, BM25Retriever)


def test_invalid_strategy_is_rejected(document):
    with pytest.raises(ValueError):
        create_retriever(
            document,
            mode="invalid",
        )


def test_dense_initialization_failure_propagates(document):
    with patch(
        "veyra_reader.reader.strategy.DenseRetriever",
        side_effect=RuntimeError("Embedding service unavailable"),
    ):
        with pytest.raises(RuntimeError):
            create_retriever(
                document,
                mode="dense",
            )


def test_auto_initialization_failure_falls_back(document):
    with patch(
        "veyra_reader.reader.strategy.DenseRetriever",
        side_effect=RuntimeError("Embedding service unavailable"),
    ):
        retriever = create_retriever(
            document,
            mode="auto",
        )

    assert isinstance(retriever, BM25Retriever)


def test_auto_query_failure_falls_back():
    primary = FakeRetriever(
        error=RuntimeError("Ollama stopped responding")
    )
    fallback = FakeRetriever(
        result=[("lexical-evidence", 1.0)]
    )

    retriever = FallbackRetriever(
        primary=primary,
        fallback=fallback,
    )

    results = retriever.search("speech recognition")

    assert results == [("lexical-evidence", 1.0)]
    assert primary.calls == 1
    assert fallback.calls == 1


def test_successful_dense_query_skips_fallback():
    primary = FakeRetriever(
        result=[("semantic-evidence", 1.0)]
    )
    fallback = FakeRetriever(
        result=[("lexical-evidence", 1.0)]
    )

    retriever = FallbackRetriever(
        primary=primary,
        fallback=fallback,
    )

    results = retriever.search("speech recognition")

    assert results == [("semantic-evidence", 1.0)]
    assert fallback.calls == 0


def test_unexpected_programming_error_is_not_swallowed():
    primary = FakeRetriever(
        error=TypeError("Unexpected API misuse")
    )

    retriever = FallbackRetriever(
        primary=primary,
        fallback=FakeRetriever(),
    )

    with pytest.raises(TypeError):
        retriever.search("example")
