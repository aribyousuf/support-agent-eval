"""Axial coding: cluster open codes into a failure taxonomy, then label every trace.

An LLM may *propose* groupings of notes you already wrote (it must not invent
failure types or do open coding itself). You review, rename, merge and split,
then save the taxonomy as YAML; it becomes the team's shared vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..llm import LLMClient, Message
from .open_coding import Annotation

AXIAL_PROMPT = """Below are short notes an engineer wrote while reading traces of a customer-support chatbot for an outdoor-gear shop. Each note describes the first problem seen in one trace.

Group the notes into a small number of distinct failure categories. Put notes together only if they would need the same kind of fix. For each category give a short title, a one-line definition, and the numbers of the notes it contains. Use only problems that appear in the notes; do not add categories of your own.

Return JSON: {{"categories": [{{"name": "...", "definition": "...", "note_ids": [1, 2]}}]}}

NOTES:
{notes}"""

ASSIGN_PROMPT = """Failure categories for a customer-support chatbot:
{taxonomy}

Which categories (0, 1 or 2) does this annotation describe? Use exact category names.
Return JSON: {{"labels": ["..."]}}

NOTE: {note}"""


@dataclass
class FailureMode:
    name: str
    definition: str
    examples: list[str] = field(default_factory=list)


def propose_taxonomy(
    annotations: list[Annotation], client: LLMClient, model: str
) -> list[FailureMode]:
    notes = [a.open_code for a in annotations if a.open_code]
    if not notes:
        return []
    numbered = "\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1))
    comp = client.complete(
        [Message(role="user", content=AXIAL_PROMPT.format(notes=numbered))],
        model=model,
        purpose="analysis.axial",
        temperature=0.0,
        json_mode=True,
    )
    modes = []
    for c in comp.json().get("categories", []):
        ids = [i for i in c.get("note_ids", []) if isinstance(i, int) and 1 <= i <= len(notes)]
        modes.append(
            FailureMode(c["name"], c.get("definition", ""), [notes[i - 1] for i in ids[:3]])
        )
    return modes


def save_taxonomy(path: Path, modes: list[FailureMode]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"name": m.name, "definition": m.definition, "examples": m.examples} for m in modes]
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def load_taxonomy(path: Path) -> list[FailureMode]:
    return [FailureMode(**d) for d in yaml.safe_load(path.read_text(encoding="utf-8")) or []]


def assign_failure_modes(
    annotations: list[Annotation], modes: list[FailureMode], client: LLMClient, model: str
) -> list[Annotation]:
    """Map each open code onto the taxonomy. Review the assignments afterwards."""
    names = {m.name for m in modes}
    tax = "\n".join(f"- {m.name}: {m.definition}" for m in modes)
    for a in annotations:
        if not a.open_code:
            a.failure_modes = []
            continue
        comp = client.complete(
            [Message(role="user", content=ASSIGN_PROMPT.format(taxonomy=tax, note=a.open_code))],
            model=model,
            purpose="analysis.assign",
            temperature=0.0,
            json_mode=True,
        )
        a.failure_modes = [lbl for lbl in comp.json().get("labels", []) if lbl in names]
    return annotations
