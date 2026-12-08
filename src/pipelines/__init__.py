"""Pipeline registry — routes to the correct pipeline implementation.

Functions:
    get_pipeline: Create a pipeline instance from a pipeline type string.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig


def get_pipeline(
    pipeline_type: str,
    cfg: DictConfig,
    run_dir: Path,
    run_id: str,
) -> "BasePipeline":
    """Return the appropriate pipeline for *pipeline_type*.

    Supported types: zero_shot, rag, finetune.

    Raises :class:`ValueError` for unknown types.
    """
    pipeline_type = pipeline_type.lower().strip()

    if pipeline_type == "zero_shot":
        from src.pipelines.zero_shot import ZeroShotPipeline
        return ZeroShotPipeline(cfg, run_dir, run_id)
    elif pipeline_type == "rag":
        from src.pipelines.rag import RAGPipeline
        return RAGPipeline(cfg, run_dir, run_id)
    elif pipeline_type == "finetune":
        from src.pipelines.finetune import FineTunePipeline
        return FineTunePipeline(cfg, run_dir, run_id)
    else:
        raise ValueError(
            f"Unknown pipeline type: '{pipeline_type}'. "
            f"Supported: zero_shot, rag, finetune."
        )


__all__ = ["get_pipeline"]
