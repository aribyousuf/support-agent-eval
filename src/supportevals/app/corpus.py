"""Load the policy corpus and split it into chunks.

Chunking is a tunable variable (Chapter 7): ``fixed`` uses a sliding window of
``size`` tokens with ``overlap``; ``structural`` splits on markdown sections and
only falls back to the window for long sections. Both prepend the document and
section title (contextual augmentation) so chunks are self-contained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..text import slugify


@dataclass(frozen=True)
class Document:
    id: str  # e.g. "en/returns"
    lang: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "en/returns#return-window-0"
    doc_id: str
    lang: str
    section: str
    text: str


def load_corpus(root: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(root.glob("*/*.md")):
        lang = path.parent.name
        text = path.read_text(encoding="utf-8")
        first = text.splitlines()[0] if text else path.stem
        docs.append(Document(f"{lang}/{path.stem}", lang, first.lstrip("# ").strip(), text))
    return docs


def _sections(doc: Document) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current, buf = "intro", list[str]()
    for line in doc.text.splitlines():
        if line.startswith("## "):
            if buf and " ".join(buf).strip():
                sections.append((current, " ".join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line.strip())
    if buf and " ".join(buf).strip():
        sections.append((current, " ".join(buf).strip()))
    return sections


def _window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    step = size - overlap
    out = []
    for start in range(0, max(1, len(words)), step):
        piece = words[start : start + size]
        if piece:
            out.append(piece)
        if start + size >= len(words):
            break
    return out


def chunk_documents(
    docs: list[Document], *, strategy: str = "structural", size: int = 120, overlap: int = 40
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        if strategy == "structural":
            for section, body in _sections(doc):
                header = f"{doc.title} - {section}."
                for i, piece in enumerate(_window(body.split(), size, overlap)):
                    chunks.append(
                        Chunk(
                            id=f"{doc.id}#{slugify(section)}-{i}",
                            doc_id=doc.id,
                            lang=doc.lang,
                            section=section,
                            text=f"{header} {' '.join(piece)}",
                        )
                    )
        elif strategy == "fixed":
            words = " ".join(body for _, body in _sections(doc)).split()
            for i, piece in enumerate(_window(words, size, overlap)):
                chunks.append(
                    Chunk(
                        id=f"{doc.id}#w{i}",
                        doc_id=doc.id,
                        lang=doc.lang,
                        section=f"window {i}",
                        text=f"{doc.title}. {' '.join(piece)}",
                    )
                )
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
    return chunks
