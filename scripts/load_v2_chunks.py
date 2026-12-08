#!/usr/bin/env python3
"""Recover the exact chunk TEXT the v2 arms were run on, and prove it is exact.

`chunk_manifest.jsonl` records every chunk's id, document and character offsets, but not
its text — so no Stage 3 experiment can read a chunk back out of a finished run. This
re-runs the pipeline's own `legal_structure` chunker over the same split and then
**verifies** the result against a run's manifest before handing anything back.

Verification is the point. Stage 3 asks what the model computed *on a given chunk*; if the
text is off by a chunker setting or a corpus change, every probe and every feature is
attributing to the wrong input, silently. So `load_chunks` raises unless, for every chunk
id in the manifest, the regenerated chunk matches on `doc_id`, `start_char` and `end_char`.
Gate V10 already established that all 14 arms consumed byte-identical chunk sets, so
matching any one arm's manifest is sufficient.

Reuses `get_chunker` and `StageARunner.load_data`'s corpus conventions rather than
reimplementing document discovery — the fuzzy service-directory matching in particular is
subtle and has its own history.

    from load_v2_chunks import load_chunks
    chunks = load_chunks()                      # {chunk_id: Chunk}, verified
    chunks = load_chunks(run_dir=..., limit=200)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import _bootstrap  # noqa: F401,E402

from omegaconf import OmegaConf  # noqa: E402

from src.pipelines.stage_a import StageARunner  # noqa: E402
from src.utils.config import load_experiment_config  # noqa: E402

DEFAULT_RUN = Path("DATA_ROOT/experiments/zero_shot/v2_g327b-zs_ws")
DEFAULT_CONFIG = "configs/v2_zeroshot.yaml"


def _manifest(run_dir: Path) -> dict:
    p = run_dir / "chunk_manifest.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"no chunk_manifest.jsonl in {run_dir}")
    out = {}
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            d = json.loads(line)
            out[d["chunk_id"]] = d
    return out


def load_chunks(run_dir: Path | str = DEFAULT_RUN,
                config: str = DEFAULT_CONFIG,
                limit: int | None = None,
                strict: bool = True) -> dict:
    """{chunk_id: Chunk} for a finished run, verified against its manifest."""
    run_dir = Path(run_dir)
    man = _manifest(run_dir)

    # cwd matters: `_ref` paths inside the experiment config resolve relative to it
    import os
    os.chdir(REPO)
    cfg = load_experiment_config(config, cli_overrides=["model.provider=mock"])

    # A scratch run_dir. StageARunner writes its manifest into run_dir, and this must
    # never point at a real run: overwriting a finished arm's chunk_manifest.jsonl would
    # destroy the very record we are verifying against.
    tmp = Path("SCRATCH/tmp/chunk_recovery")
    tmp.mkdir(parents=True, exist_ok=True)
    arm = str(OmegaConf.select(cfg, "pipeline", default="zero_shot"))
    runner = StageARunner(cfg, tmp, "chunk_recovery", arm=arm)

    # Document loading is BasePipeline.load_data -- the split parsing and the fuzzy
    # service-directory matching there are correct and have their own history, so they
    # are reused verbatim rather than reimplemented. Mirrors run_stage_a.py's _Loader.
    from src.pipelines.base import BasePipeline

    class _Loader(BasePipeline):
        @property
        def model(self):  # pragma: no cover - never reached
            raise NotImplementedError("chunk recovery never generates")

        def generate_findings(self, chunks):  # pragma: no cover - never reached
            raise NotImplementedError("chunk recovery never generates")

    docs = _Loader(cfg, tmp, "chunk_recovery").load_data()
    chunks = {c.chunk_id: c for c in runner.chunk_documents(docs)}

    missing = [k for k in man if k not in chunks]
    extra = [k for k in chunks if k not in man]
    mismatched = []
    for cid, m in man.items():
        c = chunks.get(cid)
        if c is None:
            continue
        # doc_id compares as a string; the offsets as ints. Doing int() on all three is
        # the bug this comment replaces.
        if m.get("doc_id") is not None and str(c.doc_id) != str(m["doc_id"]):
            mismatched.append((cid, "doc_id", c.doc_id, m["doc_id"]))
            continue
        for field in ("start_char", "end_char"):
            got, want = getattr(c, field, None), m.get(field)
            if want is None or got is None:
                continue
            if int(got) != int(want):
                mismatched.append((cid, field, int(got), int(want)))
                break

    report = {"manifest": len(man), "regenerated": len(chunks),
              "missing": len(missing), "extra": len(extra),
              "mismatched": len(mismatched)}
    if strict and (missing or mismatched):
        raise RuntimeError(
            f"regenerated chunks do not match {run_dir.name}: {report}\n"
            f"  first missing: {missing[:3]}\n  first mismatched: {mismatched[:3]}\n"
            "The corpus or the chunker settings have changed since the run. Stage 3 "
            "results computed on these chunks would be attributed to the wrong text.")

    keep = {cid: chunks[cid] for cid in man if cid in chunks}
    if limit:
        keep = dict(list(keep.items())[:limit])
    keep["__report__"] = report  # type: ignore[assignment]
    return keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()
    chunks = load_chunks(args.run_dir, args.config, strict=False)
    rep = chunks.pop("__report__")
    print(f"run      : {Path(args.run_dir).name}")
    print(f"manifest : {rep['manifest']} chunks")
    print(f"regen    : {rep['regenerated']} chunks")
    print(f"missing  : {rep['missing']}   extra: {rep['extra']}   "
          f"offset-mismatched: {rep['mismatched']}")
    ok = rep["missing"] == 0 and rep["mismatched"] == 0
    if chunks:
        c = next(iter(chunks.values()))
        print(f"\nexample  : {c.chunk_id}\n  {c.text[:200]!r}")
    print("\nCHUNK RECOVERY " + ("VERIFIED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
