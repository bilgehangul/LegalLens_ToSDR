"""Experiment config loading and ``_ref`` resolution.

This lived inside ``scripts/run_experiment.py`` in v1, which meant any other entry
point that wanted a resolved config had to import the whole experiment runner --
pipeline registry, tiktoken, tracking -- to get at two functions. v2 has three entry
points (``run_stage_a.py``, ``consolidate.py``, ``run_experiment.py``) and they must
all resolve configs the same way, so the loader is library code here and
``run_experiment.py`` re-exports it for its existing callers.

Two ordering rules are load-bearing and easy to break:

1. CLI overrides merge *before* ``_ref`` resolution, so ``model._ref=models/gpt5.yaml``
   works from the command line.
2. ``_ref`` files load with ``resolve=False``, so a ``${infra.paths.models_dir}``
   interpolation in a model config survives until the whole config is merged. Resolving
   eagerly would raise, because at load time the model config cannot see ``infra``.
"""

from __future__ import annotations

from pathlib import Path

import tiktoken
from omegaconf import DictConfig, OmegaConf


def resolve_refs(cfg: DictConfig, base_dir: Path) -> DictConfig:
    """Recursively resolve ``_ref`` keys in *cfg*.

    For each dict node containing a ``_ref`` key:
    1. Load the referenced YAML file relative to *base_dir*.
    2. Recursively resolve any ``_ref`` keys in the loaded config.
    3. Merge remaining keys from the referencing node as overrides
       (overrides win over referenced values).
    4. Remove the ``_ref`` key from the result.

    Returns a new :class:`DictConfig` with all ``_ref`` keys resolved.
    """
    container = OmegaConf.to_container(cfg, resolve=False)
    return OmegaConf.create(_resolve_container(container, base_dir))


def _resolve_container(obj: dict | list | object, base_dir: Path) -> object:
    """Recursively walk *obj* resolving ``_ref`` in any dict nodes."""
    if isinstance(obj, dict):
        if "_ref" in obj:
            ref_path = base_dir / obj["_ref"]
            referenced = OmegaConf.to_container(
                OmegaConf.load(str(ref_path)), resolve=False
            )
            referenced = _resolve_container(referenced, base_dir)
            overrides = {k: v for k, v in obj.items() if k != "_ref"}
            overrides = _resolve_container(overrides, base_dir)
            if isinstance(referenced, dict):
                referenced.update(overrides)
                return referenced
            # A non-dict referenced file cannot take overrides.
            return referenced
        return {k: _resolve_container(v, base_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_container(item, base_dir) for item in obj]
    return obj


def load_experiment_config(
    exp_yaml: Path | str,
    cli_overrides: list[str] | None = None,
    config_base_dir: Path | None = None,
    readonly: bool = True,
) -> DictConfig:
    """Load an experiment YAML, resolve ``_ref`` keys, apply CLI overrides.

    Parameters
    ----------
    exp_yaml:
        Path to the top-level experiment YAML file.
    cli_overrides:
        Optional dotlist overrides (e.g. ``["model.name=gpt-4o-mini"]``).
    config_base_dir:
        Base directory for resolving ``_ref`` paths. Defaults to ``Path("configs")``.
    readonly:
        Freeze the result. On by default -- a config that changes after the run
        directory has recorded it is a config that lies about what ran. Pass False
        only when the caller must inject a default before freezing it itself.
    """
    cfg = OmegaConf.load(str(exp_yaml))
    if config_base_dir is None:
        config_base_dir = Path("configs")

    # Before resolution, so a _ref introduced on the command line still resolves.
    if cli_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli_overrides))

    cfg = resolve_refs(cfg, Path(config_base_dir))

    yaml_str = OmegaConf.to_yaml(cfg)
    assert "_ref:" not in yaml_str, (
        f"Unresolved _ref keys remain in config:\n{yaml_str}"
    )

    OmegaConf.set_readonly(cfg, readonly)
    return cfg


def validate_context_fit(cfg: DictConfig, chunks: list[str]) -> None:
    """Raise if the largest chunk plus prompt overhead exceeds 80% of the window.

    80% rather than 100% because the model's own output has to fit in the same window,
    and a chunk that leaves no room to answer produces a truncated array -- which v2
    treats as a parse failure, correctly, but which is better prevented than counted.
    """
    max_context = cfg.model.max_context_tokens
    overhead = cfg.model.prompt_overhead_tokens
    threshold = 0.8 * max_context

    enc = tiktoken.get_encoding("cl100k_base")
    max_chunk_tokens = max(len(enc.encode(c)) for c in chunks) if chunks else 0

    if max_chunk_tokens + overhead > threshold:
        raise ValueError(
            f"Chunk too large for context window: "
            f"{max_chunk_tokens} chunk tokens + {overhead} overhead = "
            f"{max_chunk_tokens + overhead} > {threshold:.0f} "
            f"(80% of {max_context})"
        )
