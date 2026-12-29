"""Align a judge with human labels: few-shots from train, iterate on dev, measure on test.

The loop (write prompt -> run on dev -> TPR/TNR -> read disagreements -> refine)
is deliberately manual: reading false passes and false fails is how you learn
where the criterion is ambiguous. ``JudgeArtifact`` freezes the result so
production estimates always use the TPR/TNR measured for *that exact prompt
and model*; a changed prompt hash means the judge must be revalidated.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from ..llm import LLMClient
from .spec import FewShot, Judge, JudgeSpec, Verdict
from .splits import LabeledItem, Splits, assert_no_id_leakage
from .stats import JudgeAccuracy, judge_accuracy


@dataclass
class Disagreement:
    item_id: str
    human: bool
    judge: bool
    reasoning: str

    @property
    def kind(self) -> str:
        return "false_pass" if self.judge and not self.human else "false_fail"


@dataclass
class AlignmentReport:
    split: str
    accuracy: JudgeAccuracy
    disagreements: list[Disagreement]
    verdicts: list[Verdict]

    def summary(self) -> str:
        a = self.accuracy
        fp = sum(d.kind == "false_pass" for d in self.disagreements)
        return (
            f"{self.split}: TPR={a.tpr:.2f} TNR={a.tnr:.2f} (n_pass={a.n_pass}, n_fail={a.n_fail}); "
            f"{fp} false passes, {len(self.disagreements) - fp} false fails"
        )


@dataclass
class JudgeArtifact:
    name: str
    model: str
    prompt_hash: str
    tpr: float
    tnr: float
    n_pass: int
    n_fail: int
    test_labels: list[bool]
    test_preds: list[bool]
    few_shot_ids: list[str]
    few_shots: list[dict[str, object]] = field(
        default_factory=list
    )  # exact examples, to rebuild the prompt
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> JudgeArtifact:
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def build_spec(self, base: JudgeSpec) -> JudgeSpec:
        """Rebuild the exact validated prompt from the base rubric plus the stored few-shots."""
        shots = [FewShot(**fs) for fs in self.few_shots]  # type: ignore[arg-type]
        spec = replace(base, few_shots=shots)
        if not self.is_current(spec, self.model):
            raise ValueError(f"{base.name}: rubric changed since validation; revalidate the judge")
        return spec

    def is_current(self, spec: JudgeSpec, model: str) -> bool:
        """False after any prompt/few-shot/model change: revalidate before trusting estimates."""
        return self.prompt_hash == spec.prompt_hash() and self.model == model


InputsFn = Callable[[str], dict[str, str]]


class JudgeDeveloper:
    def __init__(
        self,
        base: JudgeSpec,
        client: LLMClient,
        model: str,
        inputs_for: InputsFn,
        notes: dict[str, str] | None = None,
    ):
        self.base, self.client, self.model, self.inputs_for = base, client, model, inputs_for
        self.notes = notes or {}

    def with_few_shots(self, splits: Splits, n_pass: int = 1, n_fail: int = 2) -> JudgeSpec:
        """Pick clear-cut examples from TRAIN only. Fails first: they teach the boundary."""
        shots: list[FewShot] = []
        fails = [i for i in splits.train if not i.label][:n_fail]
        passes = [i for i in splits.train if i.label][:n_pass]
        for item in fails + passes:
            reason = self.notes.get(item.item_id) or (
                "Meets the criterion." if item.label else "Violates the criterion."
            )
            shots.append(
                FewShot(
                    item.item_id,
                    self.inputs_for(item.item_id),
                    reason.replace('"', "'"),
                    "Pass" if item.label else "Fail",
                )
            )
        spec = replace(self.base, few_shots=shots)
        assert_no_id_leakage({s.trace_id for s in shots}, splits)
        return spec

    def evaluate(
        self, spec: JudgeSpec, items: list[LabeledItem], split_name: str
    ) -> AlignmentReport:
        judge = Judge(spec, self.client, self.model)
        verdicts = [judge.evaluate_inputs(i.item_id, self.inputs_for(i.item_id)) for i in items]
        labels = [i.label for i in items]
        preds = [v.passed for v in verdicts]
        dis = [
            Disagreement(i.item_id, i.label, v.passed, v.reasoning)
            for i, v in zip(items, verdicts, strict=True)
            if i.label != v.passed
        ]
        return AlignmentReport(split_name, judge_accuracy(labels, preds), dis, verdicts)

    def freeze(self, spec: JudgeSpec, splits: Splits) -> tuple[JudgeArtifact, AlignmentReport]:
        """Run once on the untouched test split and record TPR/TNR for production correction."""
        report = self.evaluate(spec, splits.test, "test")
        art = JudgeArtifact(
            name=spec.name,
            model=self.model,
            prompt_hash=spec.prompt_hash(),
            tpr=report.accuracy.tpr,
            tnr=report.accuracy.tnr,
            n_pass=report.accuracy.n_pass,
            n_fail=report.accuracy.n_fail,
            test_labels=[i.label for i in splits.test],
            test_preds=[v.passed for v in report.verdicts],
            few_shot_ids=[s.trace_id for s in spec.few_shots],
            few_shots=[asdict(s) for s in spec.few_shots],
        )
        return art, report
