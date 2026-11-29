from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "retrieval.yaml"
INTENTS = ("job_search", "resume_match", "resume_lookup")


@dataclass(frozen=True)
class RetrievalSettings:
    dense: float
    sparse: float
    k: int
    # Resume Match only: size N of the Target Role candidate pool (ADR 0004)
    pool_size: int | None = None

    @property
    def weights(self) -> tuple[float, float]:
        return (self.dense, self.sparse)


@lru_cache
def load_retrieval_config(path: Path = _CONFIG_PATH) -> dict[str, RetrievalSettings]:
    raw = yaml.safe_load(path.read_text())
    missing = [i for i in INTENTS if i not in raw]
    if missing:
        raise ValueError(f"{path} is missing settings for intents: {missing}")
    config = {}
    for intent, cfg in raw.items():
        if intent == "resume_match" and cfg.get("pool_size") is None:
            raise ValueError(f"{path}: resume_match needs pool_size (Target Role candidate pool, ADR 0004)")
        pool_size = int(cfg["pool_size"]) if cfg.get("pool_size") is not None else None
        settings = RetrievalSettings(float(cfg["dense"]), float(cfg["sparse"]), int(cfg["k"]), pool_size)
        if settings.dense < 0 or settings.sparse < 0 or settings.k <= 0 or (pool_size is not None and pool_size <= 0):
            raise ValueError(f"Invalid retrieval settings for {intent}: {cfg}")
        config[intent] = settings
    return config
