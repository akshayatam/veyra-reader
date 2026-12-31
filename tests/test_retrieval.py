import pytest

from veyra_reader.reader.document import load_document
from veyra_reader.reader.retrieval import (
    BM25Retriever,
    retrieve_reading_context,
)


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "article.txt"
    path.write_text(
        "Speech recognition converts audio into text.\n\n"
        "Rainfall is measured using weather instruments.\n\n"
        "A compiler converts source code into instructions.\n\n"
        "Voice activity detection identifies speech in audio."
    )
    return load_document(path)


def test_retrieval_finds_distant_segment(document):
    results = BM25Retriever(document).search(
        "speech recognition audio",
        limit=2,
    )

    assert results[0][0].index == 0


def test_current_position_is_preserved(document):
    context = retrieve_reading_context(
        document,
        current_index=2,
        question="speech recognition audio",
    )

    indices = {segment.index for segment in context.segments}

    assert 0 in indices
    assert 2 in indices
    assert context.current_index == 2


def test_no_matching_query_keeps_current(document):
    context = retrieve_reading_context(
        document,
        current_index=2,
        question="quantum entanglement",
    )

    assert [s.index for s in context.segments] == [2]


def test_context_respects_segment_budget(document):
    context = retrieve_reading_context(
        document,
        current_index=2,
        question="speech audio",
        max_segments=2,
    )

    assert len(context.segments) <= 2


def test_invalid_budget_is_rejected(document):
    with pytest.raises(ValueError):
        retrieve_reading_context(
            document,
            current_index=0,
            question="speech",
            max_segments=0,
        )

def test_section_aware_retrieval(tmp_path):
    path = tmp_path / "article.md"

    path.write_text(
        "## Audio Processing\n\n"
        "The system transforms incoming signals.\n\n"
        "## Database Management\n\n"
        "The system stores information."
    )

    document = load_document(path)

    plain = BM25Retriever(document)
    section_aware = BM25Retriever(
        document,
        include_section=True,
    )

    plain_results = plain.search(
        "audio processing signals",
        limit=4,
    )

    section_results = section_aware.search(
        "audio processing signals",
        limit=4,
    )

    # Both retrieve the relevant passage.
    assert any(
        segment.index == 1
        for segment, _ in plain_results
    )

    # Section-aware indexing incorporates heading vocabulary.
    assert "audio" in section_aware.tokens[1]
    assert "processing" in section_aware.tokens[1]

    # Plain BM25 does not include inherited heading terms.
    assert "audio" not in plain.tokens[1]
    assert "processing" not in plain.tokens[1]

    assert any(
        segment.index == 1
        for segment, _ in section_results
    )

def test_injected_retriever_preserves_current_segment(document):
    class InjectedRetriever:
        def search(self, query, *, limit=5):
            return [
                (document.segments[0], 1.0)
            ]

    context = retrieve_reading_context(
        document,
        current_index=2,
        question="What does this document discuss?",
        retriever=InjectedRetriever(),
    )

    indices = {
        segment.index
        for segment in context.segments
    }

    assert 2 in indices
    assert 0 in indices
