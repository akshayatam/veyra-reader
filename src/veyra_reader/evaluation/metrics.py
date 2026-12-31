def score_question(
    gold: set[str],
    ranked: list[str],
) -> dict[str, float]:
    """Calculate retrieval metrics for answerable questions."""
    if not gold:
        raise ValueError(
            "Retrieval metrics require gold evidence"
        )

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
