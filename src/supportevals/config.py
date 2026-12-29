"""Typed configuration loaded from YAML with environment overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


class Models(BaseModel):
    agent: str
    judge: str
    proxy: str
    simulator: str
    embedding: str


class AgentCfg(BaseModel):
    temperature: float = 0.2
    max_steps: int = 6
    retrieval_k: int = 4
    write_tool_policy: Literal["confirm", "autonomous"] = "confirm"


class RetrievalCfg(BaseModel):
    method: Literal["bm25", "tfidf", "hybrid", "embedding"] = "hybrid"
    chunk_size: int = 120
    chunk_overlap: int = 40
    chunking: Literal["fixed", "structural"] = "structural"


class JudgeCfg(BaseModel):
    temperature: float = 0.0
    bootstrap_iterations: int = 5000
    min_tpr: float = 0.85
    min_tnr: float = 0.85


class CICfg(BaseModel):
    thresholds: dict[str, float] = Field(default_factory=dict)
    repeats: int = 1


class MonitoringCfg(BaseModel):
    sample_rate: float = 0.05
    mix: dict[str, float] = Field(
        default_factory=lambda: {"failure": 0.5, "uncertainty": 0.3, "random": 0.2}
    )
    alert_lower_bound: float = 0.85


class Paths(BaseModel):
    corpus: str = "data/corpus"
    db: str = "data/db"
    traces: str = "runs/traces.jsonl"
    cache: str = ".cache/llm"
    labels: str = "data/labels"
    golden: str = "data/golden/golden.jsonl"
    reports: str = "reports"

    def resolve(self, name: str) -> Path:
        p = Path(getattr(self, name))
        return p if p.is_absolute() else PROJECT_ROOT / p


class Settings(BaseModel):
    provider: Literal["mock", "openai"] = "mock"
    models: Models
    agent: AgentCfg = AgentCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    judges: JudgeCfg = JudgeCfg()
    ci: CICfg = CICfg()
    monitoring: MonitoringCfg = MonitoringCfg()
    paths: Paths = Paths()


def load_settings(path: str | Path | None = None) -> Settings:
    cfg_path = Path(path or os.environ.get("SEVALS_CONFIG") or DEFAULT_CONFIG)
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if provider := os.environ.get("SEVALS_PROVIDER"):
        raw["provider"] = provider
    return Settings.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
