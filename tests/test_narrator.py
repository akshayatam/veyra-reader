from veyra_reader.reader.document import load_document
from veyra_reader.reader.narrator import Narrator
from veyra_reader.reader.state import ReadingStateStore


class FakeSpeechEngine:
    def __init__(self, interrupt_on=None):
        self.spoken = []
        self.interrupt_on = interrupt_on
        self.stopped = False

    def speak(self, text, *, voice, speed):
        if text == self.interrupt_on:
            self.interrupt_on = None
            raise KeyboardInterrupt

        self.spoken.append(text)

    def stop(self):
        self.stopped = True


def make_document(tmp_path):
    path = tmp_path / "article.txt"
    path.write_text("First sentence. Second sentence. Third sentence.")

    return load_document(path)


def test_narrates_all_segments(tmp_path):
    doc = make_document(tmp_path)
    store = ReadingStateStore(tmp_path / "state.json")
    speech = FakeSpeechEngine()

    narrator = Narrator(speech, store)
    narrator.read(doc)

    assert speech.spoken == [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]

    assert store.load(doc) == 3


def test_interruption_saves_position(tmp_path):
    doc = make_document(tmp_path)
    store = ReadingStateStore(tmp_path / "state.json")

    speech = FakeSpeechEngine(interrupt_on="Second sentence.")

    narrator = Narrator(
        speech,
        store,
        command_provider=lambda _: "q",
    )

    narrator.read(doc)

    assert speech.stopped is True
    assert store.load(doc) == 1


def test_resume_after_restart(tmp_path):
    doc = make_document(tmp_path)
    store = ReadingStateStore(tmp_path / "state.json")

    store.save(doc, 1)

    speech = FakeSpeechEngine()
    narrator = Narrator(speech, store)
    narrator.read(doc)

    assert speech.spoken == [
        "Second sentence.",
        "Third sentence.",
    ]


def test_reset_completed_document(tmp_path):
    doc = make_document(tmp_path)
    store = ReadingStateStore(tmp_path / "state.json")

    store.save(doc, len(doc.segments))

    speech = FakeSpeechEngine()
    narrator = Narrator(speech, store)

    narrator.read(doc)
    assert speech.spoken == []

    narrator.read(doc, reset=True)
    assert len(speech.spoken) == 3


def test_next_skips_interrupted_segment(tmp_path):
    doc = make_document(tmp_path)
    store = ReadingStateStore(tmp_path / "state.json")

    speech = FakeSpeechEngine(interrupt_on="Second sentence.")

    narrator = Narrator(
        speech,
        store,
        command_provider=lambda _: "n",
    )

    narrator.read(doc)

    assert speech.spoken == [
        "First sentence.",
        "Third sentence.",
    ]

    assert store.load(doc) == 3
