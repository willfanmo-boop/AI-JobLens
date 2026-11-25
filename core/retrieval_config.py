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
        settings = RetrievalSettings(float(cfg["dense"]), float(cfg["sparse"]), int(cfg["k"]))
        if settings.dense < 0 or settings.sparse < 0 or settings.k <= 0:
            raise ValueError(f"Invalid retrieval settings for {intent}: {cfg}")
        config[intent] = settings
    return config
