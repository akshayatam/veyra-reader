import json
from pathlib import Path
from statistics import mean

from veyra_reader.reader.document import load_document
from veyra_reader.reader.retrieval import BM25Retriever
from veyra_reader.evaluation.metrics import score_question


ROOT = Path(__file__).resolve().parent

DOCUMENT = ROOT / "fixtures/long_document.md"
QUESTIONS = ROOT / "long_document_questions.json"

OUTPUT = (
    ROOT.parent
    / "reports/phase06/long_document/bm25_results.json"
)


def score_question(
    gold: set[str],
    ranked: list[str],
) -> dict:
    """Calculate retrieval metrics for one answerable question."""
    if not gold:
        raise ValueError("Retrieval metrics require gold evidence")

    def recall_at(k: int) -> float:
        return len(gold & set(ranked[:k])) / len(gold)

    first_rank = next(
        (
            position
            for position, identifier in enumerate(ranked, 1)
            if identifier in gold
        ),
        None,
    )

    return {
        "recall_at_1": recall_at(1),
        "recall_at_3": recall_at(3),
        "recall_at_5": recall_at(5),
        "reciprocal_rank": (
            1.0 / first_rank if first_rank else 0.0
        ),
    }


def evaluate(
    *,
    include_section: bool = False,
) -> dict:
    document = load_document(DOCUMENT)
    cases = json.loads(QUESTIONS.read_text("utf-8"))
    retriever = BM25Retriever(
        document,
        include_section=include_section,
    )

    valid_ids = {
        f"S{segment.index:04d}"
        for segment in document.segments
    }

    records = []

    for case in cases:
        gold = set(case["evidence"])

        if not gold <= valid_ids:
            raise ValueError(
                f"Invalid evidence labels in {case['id']}"
            )

        matches = retriever.search(
            case["question"],
            limit=len(document.segments),
        )

        ranked = [
            f"S{segment.index:04d}"
            for segment, _score in matches
        ]

        record = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "gold": sorted(gold),
            "top_5": ranked[:5],
            "scores": {},
        }

        if gold:
            record["scores"] = score_question(
                gold,
                ranked,
            )
        else:
            # This is not an answerability-accuracy metric.
            # It only records whether retrieval returned any hits.
            record["has_lexical_hits"] = bool(ranked)

        records.append(record)

    scored = [
        record["scores"]
        for record in records
        if record["scores"]
    ]

    summary = {
        "document_segments": len(document.segments),
        "total_questions": len(records),
        "answerable_questions": len(scored),
        "recall_at_1": mean(
            row["recall_at_1"] for row in scored
        ),
        "recall_at_3": mean(
            row["recall_at_3"] for row in scored
        ),
        "recall_at_5": mean(
            row["recall_at_5"] for row in scored
        ),
        "mrr": mean(
            row["reciprocal_rank"] for row in scored
        ),
    }

    for category in ("exact", "paraphrase"):
        subset = [
            record["scores"]
            for record in records
            if record["category"] == category
        ]

        summary[f"{category}_recall_at_5"] = mean(
            item["recall_at_5"] for item in subset
        )

    return {
        "strategy": (
            "section_bm25"
            if include_section
            else "plain_bm25"
        ),
        "document_version": document.version,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    for include_section, name in (
        (False, "plain_bm25"),
        (True, "section_bm25"),
    ):
        result = evaluate(
            include_section=include_section,
        )

        output = OUTPUT.parent / f"{name}.json"

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        print(f"\n{name}")
        print(json.dumps(result["summary"], indent=2))
        print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
