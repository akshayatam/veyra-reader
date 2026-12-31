from dataclasses import dataclass, field

from veyra_reader.llm.qa import DocumentQA, GroundedAnswer
from veyra_reader.reader.document import Document
from veyra_reader.reader.retrieval import (
    Retriever,
    retrieve_reading_context,
)


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str


@dataclass
class DocumentConversation:
    document: Document
    qa: DocumentQA
    current_index: int
    max_history: int = 3
    retriever: Retriever | None = None
    history: list[ConversationTurn] = field(
        default_factory=list
    )

    def ask(self, question: str) -> GroundedAnswer:
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if self.max_history < 0:
            raise ValueError("max_history cannot be negative")

        # Basic query expansion for referential follow-ups.
        retrieval_query = question

        referential = {
            "it",
            "that",
            "this",
            "they",
            "them",
            "those",
            "these",
        }

        words = set(question.lower().split())

        if self.history and words & referential:
            retrieval_query = (
                self.history[-1].question
                + " "
                + question
            )

        context = retrieve_reading_context(
            self.document,
            self.current_index,
            retrieval_query,
            retriever=self.retriever,
        )

        response = self.qa.ask(
            question=question,
            context=context,
            history=(
                tuple(self.history[-self.max_history:])
                if self.max_history
                else ()
            ),
        )

        self.history.append(
            ConversationTurn(
                question=question,
                answer=response.answer,
            )
        )

        if self.max_history:
            self.history = self.history[-self.max_history:]
        else:
            self.history.clear()

        return response
