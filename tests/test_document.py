import pytest

from veyra_reader.reader.document import load_document


def test_document_segmentation(tmp_path):
    path = tmp_path / "article.md"
    path.write_text(
        "# Example\n\nFirst sentence. Second sentence!\n\n## Details\n\nThird sentence?"
    )

    document = load_document(path)

    assert len(document.segments) == 5

    assert [segment.text for segment in document.segments] == [
        "Example",
        "First sentence.",
        "Second sentence!",
        "Details",
        "Third sentence?",
    ]

    assert [segment.paragraph_index for segment in document.segments] == [0, 1, 1, 2, 3]


def test_code_blocks_are_skipped(tmp_path):
    path = tmp_path / "article.md"
    path.write_text(
        "Read this.\n\n```python\nprint('Not narration')\n```\n\nRead this too."
    )

    document = load_document(path)

    assert all("print" not in segment.text for segment in document.segments)


def test_empty_document_is_rejected(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text(" \n ")

    with pytest.raises(ValueError):
        load_document(path)
