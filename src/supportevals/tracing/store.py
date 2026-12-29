"""Append-only JSONL trace store (swap for an observability platform in production)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from .schema import Session, Trace


class TraceStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, traces: Iterable[Trace]) -> int:
        n = 0
        with self.path.open("a", encoding="utf-8") as fh:
            for t in traces:
                fh.write(t.model_dump_json() + "\n")
                n += 1
        return n

    def write(self, traces: Iterable[Trace]) -> int:
        if self.path.exists():
            self.path.unlink()
        return self.append(traces)

    def __iter__(self) -> Iterator[Trace]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield Trace.model_validate_json(line)

    def load(self) -> list[Trace]:
        return list(self)

    def by_id(self) -> dict[str, Trace]:
        return {t.id: t for t in self}


def write_sessions(path: Path, sessions: Iterable[Session]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in sessions:
            fh.write(s.model_dump_json() + "\n")


def read_sessions(path: Path) -> list[Session]:
    with path.open(encoding="utf-8") as fh:
        return [Session.model_validate_json(line) for line in fh if line.strip()]
