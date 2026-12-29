from pathlib import Path

from supportevals import pipeline
from supportevals.report import write_reports


def test_full_lifecycle_runs_offline(tmp_path: Path):
    ctx = pipeline.run_all(tmp_path)
    r = ctx.results
    ja = r["judge_alignment"]
    assert ja["iterations"][-1]["tnr"] > ja["iterations"][0]["tnr"]  # v2 rubric beats v1 on dev
    faith = r["monitoring"]["metrics"][0]
    truth = r["monitoring"]["true_faithfulness_rate_simulated"]
    assert (
        faith["lower"] <= truth <= faith["upper"]
    )  # corrected interval covers the simulated truth
    assert r["agreement"]["round_2_after_alignment"]["cohens_kappa_expert_pm"] >= 0.6
    md, html = write_reports(r, tmp_path / "reports")
    assert md.read_text().startswith("# Evaluation report") and html.exists()
