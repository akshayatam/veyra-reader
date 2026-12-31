import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from veyra_reader.evaluation.metrics import score_question
from veyra_reader.llm.embeddings import OllamaEmbeddings
from veyra_reader.reader.dense_retrieval import DenseRetriever
from veyra_reader.reader.document import load_document


ROOT = Path(__file__).resolve().parent

DOCUMENT = ROOT / "fixtures/long_document.md"
QUESTIONS = ROOT / "long_document_questions.json"

OUTPUT = (
    ROOT.parent
    / "reports/phase06/long_document/dense_results.json"
)


def evaluate() -> dict:
    document = load_document(DOCUMENT)
    cases = json.loads(QUESTIONS.read_text("utf-8"))

    embedder = OllamaEmbeddings(model="embeddinggemma")

    started = perf_counter()

    retriever = DenseRetriever(
        document,
        embedder,
        batch_size=32,
        include_section=True,
    )

    indexing_ms = (perf_counter() - started) * 1000

    valid_ids = {
        f"S{s.index:04d}"
        for s in document.segments
    }

    records = []

    for case in cases:
        gold = set(case["evidence"])

        if not gold <= valid_ids:
            raise ValueError(
                f"Invalid evidence labels: {case['id']}"
            )

        started = perf_counter()

        matches = retriever.search(
            case["question"],
            limit=len(document.segments),
        )

        query_ms = (perf_counter() - started) * 1000

        ranked = [
            f"S{s.index:04d}"
            for s, _score in matches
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
                if gold else {}
            ),
        }

        records.append(record)

    scored = [
        r for r in records
        if r["scores"]
    ]

    def average(metric: str, subset: list) -> float:
        return mean(
            r["scores"][metric]
            for r in subset
        )

    summary = {
        "document_segments": len(document.segments),
        "total_questions": len(records),
        "answerable_questions": len(scored),
        "indexing_ms": indexing_ms,
        "mean_query_ms": mean(
            r["query_ms"] for r in records
        ),
        "recall_at_1": average("recall_at_1", scored),
        "recall_at_3": average("recall_at_3", scored),
        "recall_at_5": average("recall_at_5", scored),
        "mrr": average("reciprocal_rank", scored),
    }

    for category in ("exact", "paraphrase"):
        subset = [
            r for r in scored
            if r["category"] == category
        ]

        summary[f"{category}_recall_at_5"] = average(
            "recall_at_5", subset
        )

    return {
        "strategy": "dense_embeddinggemma_section",
        "embedding_model": embedder.model,
        "document_version": document.version,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    result = evaluate()

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result["summary"], indent=2))
    print(f"\nSaved to: {OUTPUT}")


if __name__ == "__main__":
    main()
