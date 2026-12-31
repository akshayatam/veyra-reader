from dataclasses import dataclass

from veyra_reader.reader.document import Document, Segment


@dataclass(frozen=True)
class ReadingContext:
    document_id: str
    version: str
    title: str
    current_index: int
    total_segments: int
    section: str | None
    segments: tuple[Segment, ...]

    def to_prompt(self) -> str:
        """Format context for a future language model."""
        section = self.section or "Unspecified section"

        lines = [
            f"Document: {self.title}",
            f"Document ID: {self.document_id}",
            f"Content version: {self.version}",
            f"Current section: {section}",
            f"Current segment: {self.current_index + 1} of {self.total_segments}",
            "",
            "DOCUMENT EXCERPT:",
        ]

        for segment in self.segments:
            label = "HEADING" if segment.kind == "heading" else "TEXT"

            current = " [CURRENT]" if segment.index == self.current_index else ""

            lines.append(f"[S{segment.index:04d}] {label}{current}: {segment.text}")

        return "\n".join(lines)


def find_active_section(
    document: Document,
    index: int,
) -> str | None:
    """Find the most recent heading at or before index."""
    for segment in reversed(document.segments[: index + 1]):
        if segment.kind == "heading":
            return segment.text

    return None


def build_reading_context(
    document: Document,
    current_index: int,
    *,
    before: int = 2,
    after: int = 2,
) -> ReadingContext:
    """Build a bounded context window around a segment."""
    total = len(document.segments)

    if not 0 <= current_index < total:
        raise ValueError("Current segment index is out of range")

    if before < 0 or after < 0:
        raise ValueError("Window sizes must be non-negative")

    start = max(0, current_index - before)
    end = min(total, current_index + after + 1)

    return ReadingContext(
        document_id=document.document_id,
        version=document.version,
        title=document.title,
        current_index=current_index,
        total_segments=total,
        section=find_active_section(document, current_index),
        segments=document.segments[start:end],
    )
