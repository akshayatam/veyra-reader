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
