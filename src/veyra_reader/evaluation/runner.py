import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from veyra_reader.llm.ollama import OllamaModel
from veyra_reader.llm.qa import DocumentQA
from veyra_reader.reader.document import load_document
from veyra_reader.reader.retrieval import (
    BM25Retriever,
    retrieve_reading_context,
)


def evaluate(
    document_path: Path,
    questions_path: Path,
    *,
    model_name: str | None = None,
) -> dict:
    document = load_document(document_path)

    questions = json.loads(
        questions_path.read_text(encoding="utf-8")
    )

    retriever = BM25Retriever(document)

    model = OllamaModel(model=model_name) if model_name else None
    qa = DocumentQA(model) if model is not None else None

    records = []

    for case in questions:
        question = case["question"]
        index = case["current_index"]
        gold = set(case["evidence"])

        started = perf_counter()

        ranked = retriever.search(question, limit=5)

        retrieval_ms = (
            perf_counter() - started
        ) * 1000

        retrieved = [
            f"S{segment.index:04d}"
            for segment, _score in ranked
        ]

        recall = (
            len(gold.intersection(retrieved)) / len(gold)
            if gold
            else None
        )

        record = {
            "id": case["id"],
            "question": question,
            "answerable": case["answerable"],
            "gold_evidence": sorted(gold),
            "retrieved": retrieved,
            "recall_at_5": recall,
            "retrieval_ms": retrieval_ms,
        }

        if qa is not None:
            context = retrieve_reading_context(
                document,
                index,
                question,
                max_segments=8,
            )

            context_ids = {
                f"S{s.index:04d}"
                for s in context.segments
            }

            started = perf_counter()

            try:
                answer = qa.ask(question, context)

                record["ollama_metrics"] = dict(model.last_metrics)
                record["answer"] = answer.answer
                record["citations"] = list(answer.citations)
                record["supported"] = answer.supported

                record["answerability_correct"] = (
                    answer.supported == case["answerable"]
                )

                record["citations_valid"] = (
                    set(answer.citations) <= context_ids
                )

                record["citation_gold_overlap"] = (
                    bool(set(answer.citations) & gold)
                    if gold
                    else not answer.citations
                )

            except (RuntimeError, ValueError) as exc:
                record["error"] = str(exc)
                record["answerability_correct"] = False
                record["citations_valid"] = False
                record["citation_gold_overlap"] = False

            record["qa_ms"] = (
                perf_counter() - started
            ) * 1000
            record["estimated_total_ms"] = (
                record["retrieval_ms"] + record["qa_ms"]
            )

        records.append(record)

    scored_recall = [
        record["recall_at_5"]
        for record in records
        if record["recall_at_5"] is not None
    ]

    summary = {
        "cases": len(records),
        "retrieval_recall_at_5": (
            mean(scored_recall)
            if scored_recall
            else None
        ),
        "mean_retrieval_ms": mean(
            r["retrieval_ms"] for r in records
        ),
    }

    if qa is not None:
        summary["answerability_accuracy"] = mean(
            r["answerability_correct"]
            for r in records
        )
        summary["citation_validity_rate"] = mean(
            r["citations_valid"]
            for r in records
        )
        summary["citation_gold_overlap_rate"] = mean(
            r["citation_gold_overlap"]
            for r in records
        )
        summary["mean_qa_ms"] = mean(
            r["qa_ms"] for r in records
        )
        summary["errors"] = sum(
            "error" in r for r in records
        )

    return {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "document": str(document_path),
        "document_version": document.version,
        "model": model_name,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Veyra retrieval and Q&A."
    )

    parser.add_argument(
        "--document",
        type=Path,
        default=Path(
            "benchmarks/fixtures/voice_systems.md"
        ),
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("benchmarks/questions.json"),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Ollama model for Q&A evaluation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/phase06/evaluation.json"
        ),
    )

    args = parser.parse_args()

    result = evaluate(
        args.document,
        args.questions,
        model_name=args.model,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result["summary"], indent=2))
    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
