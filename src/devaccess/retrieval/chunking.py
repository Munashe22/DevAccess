"""Split plain document text into passages, keeping each passage's section heading.

World Bank plain-text documents have no markup, so headings are guessed from short
lines: all capitals ("LESSONS LEARNED"), numbered ("4. Lessons"), or a known section
name ("Lessons Learned"). The heading travels with every passage under it, so the
model can see that a passage comes from the Lessons section.
"""

import re
from dataclasses import dataclass

MAX_CHUNK_CHARS: int = 1200
HEADING_MAX_CHARS: int = 80

_CAPS_HEADING: re.Pattern[str] = re.compile(r"^[A-Z0-9][A-Z0-9 .,&:()/-]{2,}$")
_NUMBERED_HEADING: re.Pattern[str] = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?|[A-H]\.|[IVX]+\.)\s+[A-Z][^.]*$"
)
_NAMED_HEADING: re.Pattern[str] = re.compile(
    r"^(?:lessons?(?: learned)?|outcomes?|ratings?|key factors.*|conclusions?|annex\s+\d+.*)$",
    re.IGNORECASE,
)
_WORD_OF_FOUR_LETTERS: re.Pattern[str] = re.compile(r"[A-Za-z]{4,}")
MAX_DIGIT_SHARE: float = 0.3
_PARAGRAPH_BREAK: re.Pattern[str] = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    """One passage of one document."""

    doc_id: str
    index: int
    section: str
    text: str

    @property
    def passage_id(self) -> str:
        """Stable ID for citing this passage: '<doc_id>:<index>'."""
        return f"{self.doc_id}:{self.index}"


def _is_heading(
    line: str,
) -> bool:
    """Guess whether one line is a section heading."""
    text = line.strip()
    if not text or len(text) > HEADING_MAX_CHARS or "\n" in text:
        return False
    if text.endswith("."):
        text = text[:-1].rstrip()
    if not _WORD_OF_FOUR_LETTERS.search(text):
        return False
    compact = text.replace(" ", "")
    if compact and sum(ch.isdigit() for ch in compact) / len(compact) > MAX_DIGIT_SHARE:
        return False
    patterns = (_CAPS_HEADING, _NUMBERED_HEADING, _NAMED_HEADING)
    return any(p.match(text) for p in patterns)


def _paragraphs(
    text: str,
) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]


def _split_long(
    paragraph: str,
) -> list[str]:
    return [paragraph[i : i + MAX_CHUNK_CHARS] for i in range(0, len(paragraph), MAX_CHUNK_CHARS)]


def chunk_document(
    doc_id: str,
    text: str,
) -> list[Chunk]:
    """Split a document into passages of at most MAX_CHUNK_CHARS characters.

    Args:
        doc_id: The World Bank document ID.
        text: The document's plain text.

    Returns:
        Passages in document order, each with the nearest heading above it.
    """
    pieces: list[tuple[str, str]] = []
    section = ""
    buffer = ""
    for paragraph in _paragraphs(text):
        first_line, _, rest = paragraph.partition("\n")
        if _is_heading(first_line):
            if buffer:
                pieces.append((section, buffer))
                buffer = ""
            section = first_line.strip()
            paragraph = rest.strip()
            if not paragraph:
                continue
        for part in _split_long(paragraph):
            if buffer and len(buffer) + len(part) + 2 > MAX_CHUNK_CHARS:
                pieces.append((section, buffer))
                buffer = ""
            buffer = f"{buffer}\n\n{part}" if buffer else part
    if buffer:
        pieces.append((section, buffer))
    return [Chunk(doc_id, i, sec, body) for i, (sec, body) in enumerate(pieces)]
