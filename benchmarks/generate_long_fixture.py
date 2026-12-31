import json
from pathlib import Path

from veyra_reader.reader.document import load_document

ROOT = Path(__file__).resolve().parent

DOCUMENT_PATH = ROOT / "fixtures/long_document.md"
QUESTIONS_PATH = ROOT / "long_document_questions.json"


# Topic, defining fact, exact-match question.
TOPICS = [
    (
        "Voice Activity Detection",
        "Voice activity detection identifies speech intervals in audio.",
        "What does voice activity detection identify?",
    ),
    (
        "Speech Recognition",
        "Speech recognition converts spoken language into text.",
        "What does speech recognition convert?",
    ),
    (
        "Speech Synthesis",
        "Speech synthesis produces audio from written text.",
        "What does speech synthesis produce?",
    ),
    (
        "Speaker Diarization",
        "Speaker diarization identifies who spoke at different times.",
        "What does speaker diarization identify?",
    ),
    (
        "Noise Suppression",
        "Noise suppression reduces unwanted background sounds.",
        "What does noise suppression reduce?",
    ),
    (
        "Endpoint Detection",
        "Endpoint detection estimates when an utterance has ended.",
        "What does endpoint detection estimate?",
    ),
    (
        "Audio Resampling",
        "Audio resampling changes the sampling rate of a signal.",
        "What does audio resampling change?",
    ),
    (
        "Voice Cloning",
        "Voice cloning models the characteristics of a target voice.",
        "What does voice cloning model?",
    ),
    (
        "Speech Enhancement",
        "Speech enhancement improves the intelligibility of recorded speech.",
        "What does speech enhancement improve?",
    ),
    (
        "Streaming Recognition",
        "Streaming recognition processes incoming audio incrementally.",
        "How does streaming recognition process audio?",
    ),
    (
        "Document Chunking",
        "Document chunking divides text into smaller retrieval units.",
        "What does document chunking divide?",
    ),
    (
        "BM25 Retrieval",
        "BM25 ranks documents using lexical term statistics.",
        "How does BM25 rank documents?",
    ),
    (
        "Vector Embeddings",
        "Vector embeddings represent text as numerical vectors.",
        "How do vector embeddings represent text?",
    ),
    (
        "Hybrid Retrieval",
        "Hybrid retrieval combines lexical and semantic search signals.",
        "What does hybrid retrieval combine?",
    ),
    (
        "Context Windows",
        "Context windows limit how much information a language model receives.",
        "What do context windows limit?",
    ),
    (
        "Grounded Generation",
        "Grounded generation bases answers on supplied source evidence.",
        "What does grounded generation use as its basis?",
    ),
    (
        "Citation Validation",
        "Citation validation checks whether referenced source identifiers exist.",
        "What does citation validation check?",
    ),
    (
        "Conversation Memory",
        "Conversation memory preserves information from previous dialogue turns.",
        "What does conversation memory preserve?",
    ),
    (
        "Playback Interruption",
        "Playback interruption stops ongoing audio before narration completes.",
        "What does playback interruption stop?",
    ),
    (
        "Reading State",
        "Reading state records the current position within a document.",
        "What does reading state record?",
    ),
]


# Paraphrases intentionally avoid some exact source wording.
PARAPHRASES = [
    ("Voice Activity Detection", "How can a system locate periods of talking?"),
    ("Speech Recognition", "How can someone's words become written content?"),
    ("Speaker Diarization", "How can software distinguish different talkers?"),
    ("Noise Suppression", "What helps remove environmental sound?"),
    ("Endpoint Detection", "How can an application know I finished talking?"),
    ("Document Chunking", "Why split a large article into smaller pieces?"),
    ("Vector Embeddings", "How can text be encoded numerically?"),
    ("Conversation Memory", "How are earlier dialogue exchanges retained?"),
]


UNANSWERABLE = [
    "Who invented the first microphone?",
    "What year was the first speech recognizer patented?",
    "Which company invented vector embeddings?",
    "How much electricity does the application consume?",
]


def generate() -> tuple[Path, Path]:
    DOCUMENT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sections = []
    facts = {}

    for topic, fact, _question in TOPICS:
        facts[topic] = fact

        sections.append(
            f"## {topic}\n\n"
            f"{fact}\n\n"
            "The component operates within a local application.\n\n"
            "Its behavior can be evaluated through controlled tests.\n\n"
            "The system records performance measurements for analysis.\n\n"
            "Integration requires appropriate error handling."
        )

    DOCUMENT_PATH.write_text(
        "# Veyra Technical Systems\n\n" + "\n\n".join(sections) + "\n",
        encoding="utf-8",
    )

    document = load_document(DOCUMENT_PATH)

    def evidence_id(topic: str) -> str:
        matches = [
            f"S{segment.index:04d}"
            for segment in document.segments
            if segment.text == facts[topic]
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one evidence segment for {topic}, found {len(matches)}"
            )

        return matches[0]

    questions = []

    for number, (topic, _fact, question) in enumerate(TOPICS, start=1):
        questions.append(
            {
                "id": f"E{number:03d}",
                "category": "exact",
                "question": question,
                "evidence": [evidence_id(topic)],
            }
        )

    for number, (topic, question) in enumerate(PARAPHRASES, start=1):
        questions.append(
            {
                "id": f"P{number:03d}",
                "category": "paraphrase",
                "question": question,
                "evidence": [evidence_id(topic)],
            }
        )

    for number, question in enumerate(UNANSWERABLE, start=1):
        questions.append(
            {
                "id": f"U{number:03d}",
                "category": "unanswerable",
                "question": question,
                "evidence": [],
            }
        )

    QUESTIONS_PATH.write_text(
        json.dumps(questions, indent=2),
        encoding="utf-8",
    )

    print(f"Document segments: {len(document.segments)}")
    print(f"Questions: {len(questions)}")
    print(f"Document: {DOCUMENT_PATH}")
    print(f"Labels: {QUESTIONS_PATH}")

    return DOCUMENT_PATH, QUESTIONS_PATH


if __name__ == "__main__":
    generate()
