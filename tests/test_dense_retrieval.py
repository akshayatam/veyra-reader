import numpy as np
import pytest

from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import load_document


class FakeEmbedder:
    def embed(self, texts):
        vectors = []

        for text in texts:
            lower = text.lower()

            if "speech" in lower or "audio" in lower:
                vectors.append([1.0, 0.0])
            elif "database" in lower or "records" in lower:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])

        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "article.txt"
    path.write_text(
        "Speech recognition processes audio.\n\n"
        "Databases organize records."
    )
    return load_document(path)


def test_dense_retrieval_ranks_relevant_text(document):
    retriever = DenseRetriever(
        document,
        FakeEmbedder(),
    )

    results = retriever.search(
        "How is speech processed?",
        limit=1,
    )

    assert results[0][0].index == 0


def test_dense_retrieval_respects_limit(document):
    retriever = DenseRetriever(
        document,
        FakeEmbedder(),
    )

    assert len(
        retriever.search("audio", limit=1)
    ) == 1


def test_invalid_limit_is_rejected(document):
    retriever = DenseRetriever(
        document,
        FakeEmbedder(),
    )

    with pytest.raises(ValueError):
        retriever.search("audio", limit=0)


def test_empty_query_is_rejected(document):
    retriever = DenseRetriever(
        document,
        FakeEmbedder(),
    )

    with pytest.raises(ValueError):
        retriever.search(" ", limit=1)


def test_invalid_batch_size_is_rejected(document):
    with pytest.raises(ValueError):
        DenseRetriever(
            document,
            FakeEmbedder(),
            batch_size=0,
        )
