import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

SegmentKind = Literal["heading", "paragraph"]


@dataclass(frozen=True)
class Segment:
    index: int
    paragraph_index: int
    text: str
    kind: SegmentKind = "paragraph"


@dataclass(frozen=True)
class DocumentBlock:
    text: str
    kind: SegmentKind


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


def extract_blocks(
    content: str,
    suffix: str,
) -> list[DocumentBlock]:
    """Extract headings and prose in document order."""
    if suffix == ".txt":
        return [
            DocumentBlock(text=p.strip(), kind="paragraph")
            for p in re.split(r"\n\s*\n", content)
            if p.strip()
        ]

    blocks: list[DocumentBlock] = []
    buffer: list[str] = []
    fence_marker: str | None = None

    def flush() -> None:
        if buffer:
            blocks.append(
                DocumentBlock(
                    text=" ".join(buffer),
                    kind="paragraph",
                )
            )
            buffer.clear()

    for line in content.splitlines():
        stripped = line.strip()

        # Fenced code blocks should not be narrated.
        fence = re.match(r"^(`{3,}|~{3,})", stripped)

        if fence_marker is not None:
            if (
                fence
                and fence.group(1)[0] == fence_marker[0]
                and len(fence.group(1)) >= len(fence_marker)
            ):
                fence_marker = None
            continue

        if fence:
            flush()
            fence_marker = fence.group(1)
            continue

        if not stripped:
            flush()
            continue

        heading = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", stripped)

        if heading:
            flush()
            blocks.append(
                DocumentBlock(
                    text=heading.group(1),
                    kind="heading",
                )
            )
            continue

        if re.match(r"^\[[^\]]+\]:\s+\S+", stripped):
            continue

        if stripped.startswith("<"):
            continue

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
    return blocks


def extract_paragraphs(
    content: str,
    suffix: str,
) -> list[str]:
    """Compatibility wrapper for existing callers."""
    return [block.text for block in extract_blocks(content, suffix)]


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

    blocks = extract_blocks(
        normalized,
        source.suffix.lower(),
    )

    segments = []

    for paragraph_index, block in enumerate(blocks):
        for sentence in split_sentences(block.text):
            segments.append(
                Segment(
                    index=len(segments),
                    paragraph_index=paragraph_index,
                    text=sentence,
                    kind=block.kind,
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
