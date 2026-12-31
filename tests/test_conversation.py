from veyra_reader.llm.conversation import (
    DocumentConversation,
)
from veyra_reader.llm.qa import DocumentQA
from veyra_reader.reader.document import load_document


class FakeModel:
    def __init__(self):
        self.prompts = []

    def generate(self, *, system, user, schema):
        self.prompts.append(user)

        return {
            "answer": "It identifies speech in audio.",
            "citations": ["S0001"],
            "supported": True,
        }


def test_conversation_retains_history(tmp_path):
    path = tmp_path / "article.md"
    path.write_text(
        "# Speech Detection\n\n"
        "Voice activity detection identifies speech in audio."
    )

    document = load_document(path)
    model = FakeModel()

    conversation = DocumentConversation(
        document=document,
        qa=DocumentQA(model),
        current_index=1,
    )

    conversation.ask("What does voice activity detection do?")
    conversation.ask("How does it work?")

    assert len(conversation.history) == 2

    assert (
        "Previous user question: "
        "What does voice activity detection do?"
        in model.prompts[1]
    )


def test_history_respects_limit(tmp_path):
    path = tmp_path / "article.md"
    path.write_text(
        "# Introduction\n\n"
        "Voice activity detection identifies speech."
    )

    document = load_document(path)

    conversation = DocumentConversation(
        document=document,
        qa=DocumentQA(FakeModel()),
        current_index=1,
        max_history=2,
    )

    for i in range(5):
        conversation.ask(f"Question {i}?")

    assert len(conversation.history) == 2
    assert conversation.history[0].question == "Question 3?"
    assert conversation.history[1].question == "Question 4?"
