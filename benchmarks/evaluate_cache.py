import json
import tempfile
from pathlib import Path
from time import perf_counter

from veyra_reader.llm.embeddings import OllamaEmbeddings
from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import load_document
from veyra_reader.reader.embedding_cache import EmbeddingCache


ROOT = Path(__file__).resolve().parent

DOCUMENT = ROOT / "fixtures/long_document.md"

OUTPUT = (
    ROOT.parent
    / "reports/phase06/long_document/cache_results.json"
)


def measure_initialization(
    document,
    embedder,
    cache,
):
    start = perf_counter()

    retriever = DenseRetriever(
        document,
        embedder,
        batch_size=32,
        include_section=True,
        cache=cache,
        cache_model=f"ollama:{embedder.model}",
    )

    elapsed_ms = (perf_counter() - start) * 1000

    return retriever, {
        "initialization_ms": elapsed_ms,
        "cache_hit": retriever.cache_hit,
        "segments": len(document.segments),
    }


def main():
    document = load_document(DOCUMENT)

    embedder = OllamaEmbeddings(
        model="embeddinggemma"
    )

    # Temporary cache makes cold/warm comparisons
    # reproducible without deleting user data.
    with tempfile.TemporaryDirectory() as directory:
        cache = EmbeddingCache(Path(directory))

        cold_retriever, cold = measure_initialization(
            document, embedder, cache
        )

        warm_retriever, warm = measure_initialization(
            document, embedder, cache
        )

        # Verify the same document ranking.
        question = (
            "How can an application know I finished talking?"
        )

        cold_results = cold_retriever.search(
            question, limit=5
        )

        warm_results = warm_retriever.search(
            question, limit=5
        )

        cold_ids = [
            segment.index
            for segment, _ in cold_results
        ]

        warm_ids = [
            segment.index
            for segment, _ in warm_results
        ]

        if cold_ids != warm_ids:
            raise AssertionError(
                "Cached retrieval ranking differs"
            )

        if cold["cache_hit"] or not warm["cache_hit"]:
            raise AssertionError(
                "Unexpected cache hit/miss behavior"
            )

        speedup = (
            cold["initialization_ms"]
            / warm["initialization_ms"]
            if warm["initialization_ms"] > 0
            else None
        )

        result = {
            "model": embedder.model,
            "document_version": document.version,
            "cold": cold,
            "warm": warm,
            "initialization_speedup": speedup,
            "ranking_preserved": True,
            "top_5_indices": warm_ids,
        }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
