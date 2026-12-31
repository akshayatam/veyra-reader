import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from veyra_reader.evaluation.metrics import score_question
from veyra_reader.llm.embeddings import OllamaEmbeddings
from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import load_document
from veyra_reader.reader.hybrid_retrieval import HybridRetriever
from veyra_reader.reader.retrieval import BM25Retriever


ROOT = Path(__file__).resolve().parent

DOCUMENT = ROOT / "fixtures/long_document.md"
QUESTIONS = ROOT / "long_document_questions.json"

OUTPUT = (
    ROOT.parent
    / "reports/phase06/long_document/hybrid_results.json"
)


def evaluate() -> dict:
    document = load_document(DOCUMENT)
    cases = json.loads(
        QUESTIONS.read_text(encoding="utf-8")
    )

    embedder = OllamaEmbeddings(
        model="embeddinggemma"
    )

    # Measure construction separately from query retrieval.
    indexing_started = perf_counter()

    lexical = BM25Retriever(
        document,
        include_section=True,
    )

    dense = DenseRetriever(
        document,
        embedder,
        batch_size=32,
        include_section=True,
    )

    indexing_ms = (
        perf_counter() - indexing_started
    ) * 1000

    hybrid = HybridRetriever(
        lexical=lexical,
        dense=dense,
        rrf_k=60,
        rank_window=len(document.segments),
    )

    valid_ids = {
        f"S{s.index:04d}"
        for s in document.segments
    }

    records = []

    for case in cases:
        gold = set(case["evidence"])

        if not gold <= valid_ids:
            raise ValueError(
                f"Invalid gold evidence: {case['id']}"
            )

        started = perf_counter()

        results = hybrid.search(
            case["question"],
            limit=len(document.segments),
        )

        query_ms = (
            perf_counter() - started
        ) * 1000

        ranked = [
            f"S{segment.index:04d}"
            for segment, _ in results
        ]

        record = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "gold": sorted(gold),
            "top_5": ranked[:5],
            "query_ms": query_ms,
            "scores": (
                score_question(gold, ranked)
                if gold
                else {}
            ),
        }

        records.append(record)

    scored = [
        record
        for record in records
        if record["scores"]
    ]

    def average(metric: str, subset: list) -> float:
        return mean(
            record["scores"][metric]
            for record in subset
        )

    summary = {
        "document_segments": len(document.segments),
        "total_questions": len(records),
        "answerable_questions": len(scored),
        "indexing_ms": indexing_ms,
        "mean_query_ms": mean(
            record["query_ms"]
            for record in records
        ),
        "recall_at_1": average(
            "recall_at_1", scored
        ),
        "recall_at_3": average(
            "recall_at_3", scored
        ),
        "recall_at_5": average(
            "recall_at_5", scored
        ),
        "mrr": average(
            "reciprocal_rank", scored
        ),
    }

    for category in ("exact", "paraphrase"):
        subset = [
            record
            for record in scored
            if record["category"] == category
        ]

        summary[f"{category}_recall_at_5"] = average(
            "recall_at_5", subset
        )

    return {
        "strategy": "hybrid_rrf",
        "rrf_k": hybrid.rrf_k,
        "rank_window": hybrid.rank_window,
        "embedding_model": embedder.model,
        "document_version": document.version,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    result = evaluate()

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result["summary"], indent=2))
    print(f"\nSaved to: {OUTPUT}")


if __name__ == "__main__":
    main()
