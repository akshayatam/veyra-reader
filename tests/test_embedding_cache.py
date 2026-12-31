import numpy as np

from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import load_document
from veyra_reader.reader.embedding_cache import EmbeddingCache


class CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1

        vectors = []

        for text in texts:
            if "speech" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])

        return np.asarray(
            vectors,
            dtype=np.float32,
        )


def make_document(tmp_path, text=None):
    path = tmp_path / "article.md"

    path.write_text(
        text or (
            "## Speech Systems\n\n"
            "Speech recognition converts audio into text.\n\n"
            "The system stores reading progress."
        ),
        encoding="utf-8",
    )

    return load_document(path)


def make_retriever(
    document,
    embedder,
    cache,
    *,
    model="ollama:test",
    include_section=True,
):
    return DenseRetriever(
        document,
        embedder,
        cache=cache,
        cache_model=model,
        include_section=include_section,
    )


def test_first_load_generates_embeddings(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    retriever = make_retriever(
        document, embedder, cache
    )

    assert not retriever.cache_hit
    assert embedder.calls == 1
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1


def test_second_load_uses_cache(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    first = make_retriever(document, embedder, cache)
    second = make_retriever(document, embedder, cache)

    assert not first.cache_hit
    assert second.cache_hit
    assert embedder.calls == 1

    np.testing.assert_allclose(
        first.vectors,
        second.vectors,
    )


def test_document_change_invalidates_cache(tmp_path):
    original = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    make_retriever(original, embedder, cache)

    updated = make_document(
        tmp_path,
        "## Speech Systems\n\n"
        "Speech recognition processes voice recordings.",
    )

    retriever = make_retriever(
        updated, embedder, cache
    )

    assert not retriever.cache_hit
    assert embedder.calls == 2


def test_model_change_invalidates_cache(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    make_retriever(
        document, embedder, cache,
        model="ollama:model-a",
    )

    retriever = make_retriever(
        document, embedder, cache,
        model="ollama:model-b",
    )

    assert not retriever.cache_hit
    assert embedder.calls == 2


def test_section_setting_invalidates_cache(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    make_retriever(
        document, embedder, cache,
        include_section=True,
    )

    retriever = make_retriever(
        document, embedder, cache,
        include_section=False,
    )

    assert not retriever.cache_hit
    assert embedder.calls == 2


def test_corrupted_cache_is_rebuilt(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    make_retriever(document, embedder, cache)

    cache_file = next(
        (tmp_path / "cache").glob("*.npz")
    )

    cache_file.write_bytes(b"not-a-valid-npz")

    retriever = make_retriever(
        document, embedder, cache
    )

    assert not retriever.cache_hit
    assert embedder.calls == 2

    with np.load(
        cache_file,
        allow_pickle=False,
    ) as archive:
        assert archive["vectors"].ndim == 2


def test_search_still_embeds_query(tmp_path):
    document = make_document(tmp_path)
    cache = EmbeddingCache(tmp_path / "cache")
    embedder = CountingEmbedder()

    make_retriever(document, embedder, cache)

    retriever = make_retriever(
        document, embedder, cache
    )

    assert embedder.calls == 1

    results = retriever.search(
        "speech recognition",
        limit=1,
    )

    assert results
    assert embedder.calls == 2
