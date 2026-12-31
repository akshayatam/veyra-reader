import json

from veyra_reader.evaluation.runner import evaluate


def test_retrieval_evaluation(tmp_path):
    document = tmp_path / "document.md"

    document.write_text(
        "# Speech Recognition\n\n"
        "Speech recognition converts audio into text.\n\n"
        "# Weather\n\n"
        "Rainfall is measured using instruments."
    )

    cases = tmp_path / "questions.json"

    cases.write_text(
        json.dumps(
            [
                {
                    "id": "Q001",
                    "question": "What converts audio into text?",
                    "current_index": 3,
                    "answerable": True,
                    "evidence": ["S0001"],
                }
            ]
        )
    )

    result = evaluate(document, cases)

    assert result["summary"]["cases"] == 1
    assert result["summary"]["retrieval_recall_at_5"] == 1.0
    assert "S0001" in result["records"][0]["retrieved"]


def test_unanswerable_question_has_no_gold_evidence(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("Speech recognition converts audio.")

    cases = tmp_path / "questions.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "id": "Q002",
                    "question": "Who invented it?",
                    "current_index": 0,
                    "answerable": False,
                    "evidence": [],
                }
            ]
        )
    )

    result = evaluate(document, cases)

    assert result["records"][0]["recall_at_5"] is None
    assert result["summary"]["cases"] == 1
