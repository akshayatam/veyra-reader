import pytest

from veyra_reader.reader.context import (
    build_reading_context,
    find_active_section,
)
from veyra_reader.reader.document import load_document


@pytest.fixture
def document(tmp_path):
    source = tmp_path / "article.md"
    source.write_text(
        "# Introduction\n\n"
        "First sentence. Second sentence.\n\n"
        "## Speech Recognition\n\n"
        "Third sentence. Fourth sentence.\n\n"
        "## Synthesis\n\n"
        "Fifth sentence."
    )
    return load_document(source)


def test_headings_have_correct_kind(document):
    assert document.segments[0].kind == "heading"
    assert document.segments[3].kind == "heading"
    assert document.segments[6].kind == "heading"
    assert document.segments[4].kind == "paragraph"


def test_active_section(document):
    assert find_active_section(document, 1) == "Introduction"
    assert find_active_section(document, 4) == "Speech Recognition"
    assert find_active_section(document, 7) == "Synthesis"


def test_context_window(document):
    context = build_reading_context(
        document,
        4,
        before=2,
        after=1,
    )

    assert [s.index for s in context.segments] == [2, 3, 4, 5]
    assert context.current_index == 4
    assert context.section == "Speech Recognition"


def test_context_boundary(document):
    context = build_reading_context(
        document,
        0,
        before=10,
        after=1,
    )

    assert [s.index for s in context.segments] == [0, 1]


def test_invalid_context_position(document):
    with pytest.raises(ValueError):
        build_reading_context(document, 999)


def test_prompt_contains_source_references(document):
    context = build_reading_context(
        document,
        4,
        before=1,
        after=1,
    )

    prompt = context.to_prompt()

    assert "Speech Recognition" in prompt
    assert "[S0004] TEXT [CURRENT]" in prompt
    assert "Third sentence." in prompt
