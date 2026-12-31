import pytest

from veyra_reader.evaluation.metrics import score_question


def test_perfect_retrieval():
    scores = score_question(
        {"S0004"},
        ["S0004", "S0009", "S0012"],
    )

    assert scores["recall_at_1"] == 1.0
    assert scores["recall_at_5"] == 1.0
    assert scores["reciprocal_rank"] == 1.0


def test_relevant_result_at_rank_three():
    scores = score_question(
        {"S0004"},
        ["S0001", "S0002", "S0004"],
    )

    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_3"] == 1.0
    assert scores["reciprocal_rank"] == pytest.approx(1 / 3)


def test_missing_evidence():
    scores = score_question(
        {"S0004"},
        ["S0001", "S0002"],
    )

    assert scores["recall_at_5"] == 0.0
    assert scores["reciprocal_rank"] == 0.0


def test_multiple_gold_segments():
    scores = score_question(
        {"S0004", "S0008"},
        ["S0004", "S0002", "S0008"],
    )

    assert scores["recall_at_1"] == 0.5
    assert scores["recall_at_3"] == 1.0


def test_empty_gold_is_rejected():
    with pytest.raises(ValueError):
        score_question(set(), ["S0001"])
