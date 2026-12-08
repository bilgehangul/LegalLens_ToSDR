"""Shared embedding wrapper using sentence-transformers.

Provides a singleton-cached Embedder that reads model config from
the shared YAML config (configs/embedding/minilm.yaml by default).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


class Embedder:
    """Encode texts to dense vectors via sentence-transformers.

    Parameters
    ----------
    config_path : str
        Path to YAML with ``model_name``, ``max_seq_length``,
        ``normalize_embeddings``.
    model : SentenceTransformer | None
        Pre-built model for dependency injection (testing).
    """

    _instances: dict[str, "Embedder"] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        config_path: str = "configs/embedding/minilm.yaml",
        model: Optional[SentenceTransformer] = None,
    ) -> None:
        cfg = yaml.safe_load(Path(config_path).read_text())
        self._model_name: str = cfg["model_name"]
        self._normalize: bool = cfg.get("normalize_embeddings", True)
        max_seq: int = cfg.get("max_seq_length", 256)

        if model is not None:
            self._model = model
        else:
            self._model = SentenceTransformer(self._model_name)
            self._model.max_seq_length = max_seq

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode *texts* and return (N, dim) float32 array."""
        vecs = self._model.encode(
            texts,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        if not isinstance(vecs, np.ndarray):
            vecs = np.asarray(vecs, dtype=np.float32)
        return vecs.astype(np.float32)

    @classmethod
    def get_or_create(
        cls,
        config_path: str = "configs/embedding/minilm.yaml",
    ) -> "Embedder":
        """Return cached Embedder for *config_path* (singleton per path)."""
        with cls._lock:
            if config_path not in cls._instances:
                cls._instances[config_path] = cls(config_path)
            return cls._instances[config_path]
