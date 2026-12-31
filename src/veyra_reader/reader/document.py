import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    index: int
    paragraph_index: int
    text: str


@dataclass(frozen=True)
class Document:
    document_id: str
    version: str
    title: str
    source_path: Path
    segments: tuple[Segment, ...]


def split_sentences(text: str) -> list[str]:
    """Split basic English prose into sentences."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def extract_paragraphs(
    content: str,
    suffix: str,
) -> list[str]:
    """Extract readable paragraphs from Markdown or TXT."""
    if suffix == ".txt":
        return [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", content)
            if paragraph.strip()
        ]

    paragraphs = []
    buffer = []
    in_code_block = False

    def flush():
        if buffer:
            paragraphs.append(" ".join(buffer))
            buffer.clear()

    for line in content.splitlines():
        stripped = line.strip()

        if stripped.startswith(("```", "~~~")):
            flush()
            in_code_block = not in_code_block
            continue

        if in_code_block:
            continue

        if not stripped:
            flush()
            continue

        if re.match(r"^\[[^\]]+\]:\s+\S+", stripped):
            continue

        if stripped.startswith("<"):
            continue

        stripped = re.sub(r"^#{1,6}\s+", "", stripped)
        stripped = re.sub(r"^>\s?", "", stripped)
        stripped = re.sub(r"^[-*+]\s+", "", stripped)
        stripped = re.sub(r"^\d+[.)]\s+", "", stripped)

        stripped = re.sub(
            r"!?\[([^\]]+)\]\([^)]+\)",
            r"\1",
            stripped,
        )

        stripped = re.sub(r"[*_`~]", "", stripped)

        if stripped:
            buffer.append(stripped)

    flush()
    return paragraphs


def load_document(path: str | Path) -> Document:
    """Load and segment a Markdown or TXT document."""
    source = Path(path).expanduser().resolve()

    if source.suffix.lower() not in {".md", ".txt"}:
        raise ValueError("Only Markdown and TXT documents are supported")

    normalized = source.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

    if not normalized.strip():
        raise ValueError("Document is empty")

    document_id = sha256(str(source).encode("utf-8")).hexdigest()[:16]

    version = sha256(normalized.encode("utf-8")).hexdigest()[:16]

    title = source.stem.replace("_", " ").replace("-", " ")

    if source.suffix.lower() == ".md":
        match = re.search(
            r"^# (.+)$",
            normalized,
            re.MULTILINE,
        )
        if match:
            title = match.group(1).strip()

    paragraphs = extract_paragraphs(
        normalized,
        source.suffix.lower(),
    )

    segments = []

    for paragraph_index, paragraph in enumerate(paragraphs):
        for sentence in split_sentences(paragraph):
            segments.append(
                Segment(
                    index=len(segments),
                    paragraph_index=paragraph_index,
                    text=sentence,
                )
            )

    if not segments:
        raise ValueError("No readable text found")

    return Document(
        document_id=document_id,
        version=version,
        title=title,
        source_path=source,
        segments=tuple(segments),
    )
