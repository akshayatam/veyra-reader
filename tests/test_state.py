import pytest

from veyra_reader.reader.document import load_document
from veyra_reader.reader.state import ReadingStateStore


def test_save_and_restore_position(tmp_path):
    source = tmp_path / "example.md"
    source.write_text("One. Two. Three.")

    document = load_document(source)
    store = ReadingStateStore(tmp_path / "state.json")

    assert store.load(document) == 0

    store.save(document, 2)

    assert store.load(document) == 2


def test_changed_document_resets_position(tmp_path):
    source = tmp_path / "example.md"
    source.write_text("One. Two. Three.")

    original = load_document(source)
    store = ReadingStateStore(tmp_path / "state.json")
    store.save(original, 2)

    source.write_text("One. Two. Three. Four.")
    updated = load_document(source)

    assert store.load(updated) == 0


def test_invalid_position_is_rejected(tmp_path):
    source = tmp_path / "example.md"
    source.write_text("One. Two.")

    document = load_document(source)
    store = ReadingStateStore(tmp_path / "state.json")

    with pytest.raises(ValueError):
        store.save(document, 999)
