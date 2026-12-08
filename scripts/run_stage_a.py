#!/usr/bin/env python3
"""Run Stage A -- candidate extraction over every chunk of a split.

    python scripts/run_stage_a.py configs/v2_zeroshot.yaml \
        dataset.split_path=data/processed/splits/seed_42/test.parquet \
        model.provider=mock

Writes to ``<experiments_dir>/<arm>/<run_id>/``. Gate V4 runs at the end and the exit
code reflects it, so this can guard the Stage B submission that follows.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports

from omegaconf import OmegaConf

from src.pipelines.stage_a import (StageARunner, stage_a_model_config,
                                   verify_manifest_parity, verify_yield)
from src.tracking.registry import generate_run_id
from src.utils.config import load_experiment_config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
logger = logging.getLogger("stage_a")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", help="experiment config, e.g. configs/v2_zeroshot.yaml")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    ap.add_argument("--arm", default=None,
                    help="zero_shot | rag | finetune (default: from config)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run: skip chunks that already have a "
                         "recorded outcome and append. Requires --run-id. A 31B arm "
                         "needs ~21 h of a 24 h wall limit, and every output is already "
                         "flushed per chunk, so a timeout should cost the tail and not "
                         "the run.")
    ap.add_argument("--services", nargs="*", default=None,
                    help="restrict to these services (exact split names)")
    ap.add_argument("--n-services", type=int, default=None,
                    help="restrict to the first N services alphabetically. Selection is "
                         "by service, not by document, so a subset run still contains "
                         "whole services and Stage B has something to consolidate.")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, cli_overrides=args.overrides)
    arm = args.arm or str(OmegaConf.select(cfg, "pipeline", default="zero_shot"))

    experiments_dir = (OmegaConf.select(cfg, "tracking.experiments_dir")
                       or OmegaConf.select(cfg, "infra.tracking.experiments_dir"))
    if not experiments_dir:
        raise ValueError(
            "experiments_dir is not configured. Add `infra._ref: infra/cluster_v2.yaml` "
            "to the experiment config or set `tracking.experiments_dir`.")
    # v4 outputs never land in the v3 tree. configs/v4/* set campaign: v4 and point
    # tracking.experiments_dir at experiments_v4; a v4 config whose experiments_dir was
    # overridden back to the v3 directory is refused rather than mixed in.
    if (str(OmegaConf.select(cfg, "campaign", default="")) == "v4"
            and Path(str(experiments_dir)).name == "experiments"):
        raise ValueError(
            f"campaign v4 refuses experiments_dir={experiments_dir}: that is the v3 "
            f"tree. Use DATA_ROOT/experiments_v4.")
    if (str(OmegaConf.select(cfg, "campaign", default="")) == "v4"
            and not OmegaConf.select(cfg, "generation.stage_a_max_tokens", default=None)):
        raise SystemExit(
            "campaign v4 needs generation.stage_a_max_tokens set: one output cap for "
            "every arm is the point of the v4 config, and falling back to the model "
            "yaml's value would bring back v3's unequal caps.")

    seed = str(OmegaConf.select(cfg, "dataset.seed", default="") or "")
    run_id = args.run_id or generate_run_id(
        model=str(OmegaConf.select(cfg, "model.name", default="model")),
        strategy=arm,
        seed=f"seed{seed}" if seed else "",
        chunking=str(OmegaConf.select(cfg, "chunking.strategy", default="")),
    )
    run_dir = Path(experiments_dir) / arm / run_id
    if args.resume:
        if not args.run_id:
            raise SystemExit("--resume needs --run-id: it has to know which run to "
                             "continue, and a freshly generated id names a new one")
        if not run_dir.is_dir():
            raise SystemExit(f"--resume given but {run_dir} does not exist")
        logger.info("resuming run_dir: %s", run_dir)
    else:
        # exist_ok=False on purpose: a run-id collision must fail rather than write a
        # second arm's outputs on top of a first one's.
        run_dir.mkdir(parents=True, exist_ok=False)
        logger.info("run_dir: %s", run_dir)

    # The resolved config is the record of what ran. On resume it must still describe
    # this run, so it is compared rather than silently overwritten.
    cfg_path = run_dir / "config.resolved.yaml"
    if args.resume and cfg_path.exists():
        if OmegaConf.to_yaml(cfg) != cfg_path.read_text():
            logger.warning(
                "resume: the config differs from the one this run started with. The "
                "original is kept at config.resolved.yaml; this invocation's is written "
                "to config.resume.yaml so the difference is visible in the run dir.")
            OmegaConf.save(cfg, run_dir / "config.resume.yaml")
    else:
        OmegaConf.save(cfg, cfg_path)

    # Hashed here, before generation, because a prompt edited between two runs leaves
    # both run directories naming the same path. The resolved config records *which*
    # files; this records what was in them. See src/utils/provenance.py.
    from src.utils.provenance import stamp
    # The output cap recorded is the one Stage A sends: generation.stage_a_max_tokens
    # when the run sets one (v4), else the model block's max_tokens as in v3.
    v4_cap = OmegaConf.select(cfg, "generation.stage_a_max_tokens", default=None)
    (run_dir / "provenance.json").write_text(json.dumps(stamp(cfg, {
        "stage_a": str(OmegaConf.select(cfg, "prompt.path", default="")),
        "consolidate": str(OmegaConf.select(cfg, "consolidate.prompt_path", default="")),
    }, max_new_tokens=stage_a_model_config(cfg).get("max_tokens"),
       max_new_tokens_source=("generation.stage_a_max_tokens" if v4_cap
                              else "model.max_tokens")), indent=2))

    # -- context provider ---------------------------------------------------
    context_provider = None
    if arm == "rag":
        from src.pipelines.rag_context import build_context_provider
        # run_dir is what switches retrieval logging ON. Without it build_context_provider
        # leaves log_path None and silently writes no retrieval_log.jsonl -- which is how
        # both v2 RAG arms ran with the logging code present but never executed (#72),
        # reproducing exactly the v1 gap that code was added to close.
        context_provider = build_context_provider(cfg, run_dir=run_dir)

    runner = StageARunner(cfg, run_dir, run_id, context_provider, arm=arm)

    # -- load, chunk, manifest ---------------------------------------------
    from src.pipelines.base import BasePipeline

    class _Loader(BasePipeline):
        """Document loading only -- the split parsing and fuzzy directory matching in
        BasePipeline.load_data are correct and are reused verbatim.

        The two abstract members are generation-side and are never reached: Stage A
        owns the model and the generation loop. They raise rather than returning a
        stub so a future caller that does reach them fails loudly.
        """

        @property
        def model(self):  # pragma: no cover - never called
            raise NotImplementedError("Stage A owns the model; _Loader only loads docs")

        def generate_findings(self, chunks):  # pragma: no cover - never called
            raise NotImplementedError("Stage A owns generation; _Loader only loads docs")

    docs = _Loader(cfg, run_dir, run_id).load_data()

    # Subset by service, never by document: half a service's documents would give
    # Stage B a partial view and make its consolidation unrepresentative of a full run.
    if args.services:
        wanted = {s.lower() for s in args.services}
        docs = [d for d in docs if d.service_name.lower() in wanted]
        missing = wanted - {d.service_name.lower() for d in docs}
        if missing:
            logger.warning("no scraped documents for: %s", sorted(missing))
    elif args.n_services:
        keep = sorted({d.service_name for d in docs})[: args.n_services]
        docs = [d for d in docs if d.service_name in keep]
    if not docs:
        raise SystemExit("no documents left after the service filter")

    logger.info("documents: %d across %d services",
                len(docs), len({d.service_name for d in docs}))

    chunks = runner.chunk_documents(docs)
    if not args.resume:
        runner.write_manifest(chunks)
    logger.info("chunks: %d (median %d tokens)", len(chunks),
                sorted(c.token_count for c in chunks)[len(chunks) // 2] if chunks else 0)

    limit = OmegaConf.select(cfg, "dataset.chunk_limit", default=None)
    if limit:
        chunks = chunks[: int(limit)]
        logger.warning("chunk_limit=%s -- processing %d of them", limit, len(chunks))
        if not args.resume:
            runner.write_manifest(chunks)

    # -- generate -----------------------------------------------------------
    try:
        candidates, failures = runner.run(chunks, resume=args.resume)
    finally:
        # Entries are flushed per chunk, so a crash does not lose the log; this closes
        # the handle and is in a finally so the partial log is still readable after a
        # failed or walltime-killed run, which is when retrieval quality most needs
        # inspecting.
        close = getattr(context_provider, "close", None)
        if close is not None:
            close()

    ok, message = verify_manifest_parity(run_dir)
    logger.info(message)
    # V4 asks whether the bookkeeping is intact; V16 asks whether the run extracted
    # anything. A run where every chunk failed passes the first and must fail the second,
    # because the exit code is what stops stage_ab.sh from consolidating it (defect #83).
    yield_ok, yield_message = verify_yield(run_dir)
    logger.info(yield_message)

    report = {
        "run_id": run_id,
        "arm": arm,
        "model": str(OmegaConf.select(cfg, "model.name", default="")),
        "provider": str(OmegaConf.select(cfg, "model.provider", default="")),
        "prompt": str(OmegaConf.select(cfg, "prompt.path", default="")),
        "chunking": str(OmegaConf.select(cfg, "chunking.strategy", default="")),
        "split": str(OmegaConf.select(cfg, "dataset.split_path", default="")),
        "documents": len(docs),
        "services": len({d.service_name for d in docs}),
        "v4_manifest_parity": {"pass": ok, "message": message},
        "v16_yield": {"pass": yield_ok, "message": yield_message},
        **runner.stats,
    }
    (run_dir / "stage_a_report.json").write_text(json.dumps(report, indent=2))
    # "complete" only when it is. status.txt is what a human greps when a job ends, and
    # it said "stage_a complete: 0 candidates, 76 failures" on a run that had extracted
    # nothing at all -- true word by word, and read by nobody as the failure it was.
    (run_dir / "status.txt").write_text(
        (f"stage_a complete: {len(candidates)} candidates, {len(failures)} failures\n"
         if ok and yield_ok else
         f"stage_a FAILED: {len(candidates)} candidates, {len(failures)} failures\n"
         f"  {message}\n  {yield_message}\n"))

    print(json.dumps(report, indent=2))
    return 0 if (ok and yield_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
