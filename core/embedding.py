"""Text embedding for retrieval.

Callers depend on the `Embedder` protocol, not on BGE-M3 directly, so the model
can later move behind an HTTP service (e.g. on a GPU host) without touching
ingestion or retrieval code.
"""
import logging
import os
import threading
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


@dataclass
class Embedding:
    dense: list[float]
    # token_id -> weight; Milvus SPARSE_FLOAT_VECTOR accepts this dict directly
    sparse: dict[int, float]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[Embedding]: ...


def _default_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BGEM3Embedder:
    """BAAI/bge-m3 producing dense + sparse vectors in a single forward pass.

    ColBERT multi-vectors are deliberately not computed.
    The model is blocking and not safe to call concurrently on one device, so
    calls are serialized with a lock; async callers should use asyncio.to_thread.
    """

    dim = 1024

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        use_fp16: bool = False,
        batch_size: int = 8,
        max_length: int = 8192,
    ):
        from FlagEmbedding import BGEM3FlagModel

        self.device = device or _default_device()
        self.batch_size = batch_size
        self.max_length = max_length
        self._lock = threading.Lock()
        logger.info("Loading %s on %s (fp16=%s)...", model_name, self.device, use_fp16)
        self._model = BGEM3FlagModel(
            model_name,
            devices=self.device,
            use_fp16=use_fp16,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        logger.info("BGE-M3 loaded on %s", self.device)

    def embed(self, texts: list[str]) -> list[Embedding]:
        if not texts:
            return []
        with self._lock:
            out = self._model.encode(
                texts,
                batch_size=self.batch_size,
                max_length=self.max_length,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        return [
            Embedding(
                dense=dense.tolist(),
                sparse={int(tok): float(w) for tok, w in lexical.items()},
            )
            for dense, lexical in zip(out["dense_vecs"], out["lexical_weights"])
        ]


def load_embedder_from_env() -> Embedder:
    return BGEM3Embedder(
        model_name=os.getenv("BGE_M3_MODEL", "BAAI/bge-m3"),
        device=os.getenv("BGE_M3_DEVICE") or None,
        use_fp16=os.getenv("BGE_M3_FP16", "false").lower() == "true",
    )
