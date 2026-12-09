"""Load the Markdown knowledge files and split them into searchable chunks.

Each "## " section of a file becomes one chunk. A chunk remembers which file and
heading it came from, so answers can cite their source and so the text we embed
carries enough context to be understood on its own.
"""

from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "02-experience#3", stable across runs
    source: str  # file name, e.g. "02-experience.md"
    title: str  # document title from the front matter
    heading: str  # the "## " section heading
    topics: tuple[str, ...]  # topic tags from the front matter
    text: str  # the section body

    @property
    def embed_text(self) -> str:
        """Text sent to search: the title and heading give the body its context."""
        return f"{self.title} - {self.heading}\n{self.text}"


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split a file into its front-matter dict and its body."""
    if not raw.startswith("---\n"):
        return {}, raw
    end = raw.find("\n---\n", 4)
    if end == -1:
        return {}, raw
    meta: dict[str, str] = {}
    for line in raw[4:end].splitlines():
        key, _, value = line.partition(":")
        if key.strip():
            meta[key.strip()] = value.strip()
    return meta, raw[end + 5 :]


def _parse_topics(value: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in value.strip("[]").split(",") if t.strip())


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split an over-long section on line boundaries so no part exceeds max_chars."""
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines():
        if current and size + len(line) + 1 > max_chars:
            parts.append("\n".join(current).strip())
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        parts.append("\n".join(current).strip())
    return [p for p in parts if p]


def _sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, text) for each "## " section; the "# " title line is skipped."""
    sections: list[tuple[str, str]] = []
    heading: str | None = None
    lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if heading is not None:
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        elif heading is not None:
            lines.append(line)
    if heading is not None:
        sections.append((heading, "\n".join(lines).strip()))
    return [(h, t) for h, t in sections if t]


def load_chunks(knowledge_dir: Path | None = None, max_chars: int = 1200) -> list[Chunk]:
    """Read every .md file in the knowledge folder and return its chunks in order."""
    directory = knowledge_dir or get_settings().knowledge_dir
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        title = meta.get("title", path.stem)
        topics = _parse_topics(meta.get("topics", ""))
        n = 0
        for heading, text in _sections(body):
            for part in _split_long(text, max_chars):
                n += 1
                chunks.append(
                    Chunk(
                        id=f"{path.stem}#{n}",
                        source=path.name,
                        title=title,
                        heading=heading,
                        topics=topics,
                        text=part,
                    )
                )
    return chunks
