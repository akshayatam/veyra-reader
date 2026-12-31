import pytest

from veyra_reader.llm.qa import DocumentQA
from veyra_reader.reader.context import (
    build_reading_context,
)
from veyra_reader.reader.document import load_document


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.last_user = None

    def generate(self, *, system, user, schema):
        self.last_user = user
        return self.response


@pytest.fixture
def context(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text(
        "# Voice Activity Detection\n\n"
        "VAD identifies when a person is speaking. "
        "It separates speech from silence."
    )

    document = load_document(path)

    return build_reading_context(
        document,
        1,
        before=1,
        after=1,
    )


def test_grounded_answer(context):
    model = FakeModel(
        {
            "answer": "It detects when someone speaks.",
            "citations": ["S0001"],
            "supported": True,
        }
    )

    result = DocumentQA(model).ask(
        "What does VAD do?",
        context,
    )

    assert result.supported is True
    assert result.citations == ("S0001",)
    assert "S0001" in model.last_user


def test_insufficient_evidence(context):
    model = FakeModel(
        {
            "answer": "The document does not say.",
            "citations": [],
            "supported": False,
        }
    )

    result = DocumentQA(model).ask(
        "Who invented VAD?",
        context,
    )

    assert result.supported is False
    assert result.citations == ()


def test_invalid_citation_is_rejected(context):
    model = FakeModel(
        {
            "answer": "An unsupported claim.",
            "citations": ["S9999"],
            "supported": True,
        }
    )

    with pytest.raises(ValueError):
        DocumentQA(model).ask("Question?", context)


def test_missing_citation_is_rejected(context):
    model = FakeModel(
        {
            "answer": "An answer.",
            "citations": [],
            "supported": True,
        }
    )

    with pytest.raises(ValueError):
        DocumentQA(model).ask("Question?", context)


def test_empty_question_is_rejected(context):
    model = FakeModel({})

    with pytest.raises(ValueError):
        DocumentQA(model).ask(" ", context)
