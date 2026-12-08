#!/usr/bin/env python3
"""Run Stage B -- consolidate one Stage A run's candidates into final findings.

    python scripts/consolidate.py --run-dir /scratch/.../zero_shot/<run_id>

Reads ``candidates.jsonl`` and ``chunk_outcomes.jsonl`` from the run directory and
writes ``findings.jsonl`` and ``stage_b_report.json`` beside them. Gate V8 (every
finding traces to a real candidate) runs at the end and sets the exit code.

The consolidating model defaults to the model that produced the candidates, so an arm
consolidates its own output and the comparison between arms stays honest. Override with
``--model-config`` to use a single consolidator across every arm instead -- that is a
different experiment and the report records which was done.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports

from omegaconf import OmegaConf

from src.models.api_models import _record_api_usage
from src.models.call_record import sidecar_row
from src.pipelines.stage_b import (RAW_RESPONSES_B, StageBConsolidator, score_v14,
                                   summarise_calls, verify_provenance)
from src.utils.schema import Candidate

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
logger = logging.getLogger("stage_b")


def _commit(fh) -> None:
    """Flush *fh* all the way to the storage server.

    ``flush()`` alone only empties Python's buffer into the OS. ``/scratch`` is NFS,
    which is close-to-open consistent: the client holds the dirty pages and the server
    -- and therefore every other machine -- sees nothing until the file is closed. A
    24 h Stage B job flushing after each service still showed a zero-byte
    findings.jsonl and a zero-byte progress file to the login node hours in, which
    makes the run unauditable while it is alive and makes the resume file's survival
    depend on the node's writeback rather than on us. fsync costs one round trip per
    service, against a service that takes minutes.
    """
    fh.flush()
    os.fsync(fh.fileno())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-config", default=None,
                    help="use a different model to consolidate than the one that "
                         "produced the candidates")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--services", nargs="*", default=None,
                    help="consolidate only these services (default: all)")
    ap.add_argument("--resume", action="store_true",
                    help="skip services already recorded in stage_b_progress.jsonl "
                         "and append to the existing findings.jsonl")
    ap.add_argument("--group-size", type=int, default=None,
                    help="how many services to consolidate in one batched round. "
                         "Also the checkpoint unit: results commit after each group, "
                         "so --resume loses at most this many services. 1 reproduces "
                         "the old service-at-a-time order, and is what a hosted arm "
                         "should use so an interrupted run re-pays for at most one "
                         "service. Default: consolidate.group_size from the run's "
                         "config, else 16.")
    ap.add_argument("--allow-adapter-consolidator", action="store_true",
                    help="permit a fine-tuned model to consolidate its own candidates "
                         "(measured to not work -- see the guard below)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cand_path = run_dir / "candidates.jsonl"
    if not cand_path.exists():
        logger.error("no candidates.jsonl in %s -- run Stage A first", run_dir)
        return 2

    cfg = OmegaConf.load(run_dir / "config.resolved.yaml")
    OmegaConf.set_readonly(cfg, False)

    if args.model_config:
        # Substitute the model block into the run's own config rather than loading the
        # model file as a whole experiment. A model config's top level *is* the model
        # (name, provider, model_path, ...) with no `model:` key above it, so loading it
        # as an experiment gave a config where `model` did not exist -- every generation
        # then died on "Missing key model" and the run consolidated 105 candidates into
        # 0 findings. Caught by gate V14, which is why this is a bug report and not a
        # published number (job 9313408, the first ever use of --model-config).
        #
        # Substituting also keeps the run's consolidate.* budgets and its infra block,
        # which matters: model configs interpolate ${infra.paths.models_dir}, and those
        # resolve against the merged config at access time.
        model_path = Path(args.model_config)
        if not model_path.exists():
            model_path = Path(__file__).resolve().parents[1] / args.model_config
        if not model_path.exists():
            logger.error("--model-config %s: no such file", args.model_config)
            return 2
        swapped = OmegaConf.load(model_path)
        # Tolerate being handed a full experiment config too.
        if OmegaConf.select(swapped, "model") is not None:
            swapped = OmegaConf.select(swapped, "model")
        cfg.model = swapped

    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
        OmegaConf.set_readonly(cfg, False)

    # A fine-tuned model cannot do Stage B, and this is measured rather than suspected.
    # Job 9313424 is the controlled A/B: identical 155 candidates, identical prompt,
    # identical two services, the same base weights -- adapter loaded vs not is the only
    # difference between the two runs.
    #
    #                                  adapter        base
    #     ungrounded findings dropped       23           0
    #     alan thomson simulation      28 -> 35    28 -> 14   <- expands past its input
    #     quotes verified               21 / 61     27 / 31
    #     median title words                  9          14
    #     wall clock, 2 services       timed out       7m35s
    #
    # The cause is in the training data, not the decoding: data_prep fixes the target
    # schema at ("title", "topic", "judgment", "severity_score", "explanation",
    # "evidence_quote") with no source_candidate_ids, and the consolidation prompt was
    # never in the training mixture at all. So the adapter has no representation of
    # "cite the candidates you merged" and falls back to the one job it was trained for,
    # which is extracting from text -- hence a service coming out with more findings than
    # it had candidates.
    #
    # This is a hard stop rather than a warning because the failure is expensive and
    # late: gate V8 does catch it, but only after Stage B has spent hours, and the
    # surface reading of the result ("the fine-tuned arm finds more") is wrong in a way
    # that looks like a finding. Failing here costs seconds. The escape hatch exists
    # because re-measuring this on a future adapter is a legitimate thing to want.
    if (OmegaConf.select(cfg, "model.adapter_path")
            and not args.model_config and not args.allow_adapter_consolidator):
        logger.error(
            "refusing to consolidate with a fine-tuned model (%s).\n"
            "  Stage B needs a model that can cite source_candidate_ids; no v2 adapter "
            "was trained on that field or on the consolidation prompt.\n"
            "  Pass --model-config configs/models/<base>.yaml to hold Stage B constant, "
            "or --allow-adapter-consolidator to override deliberately.",
            OmegaConf.select(cfg, "model.name", default="?"))
        return 2

    if (str(OmegaConf.select(cfg, "campaign", default="")) == "v4"
            and not OmegaConf.select(cfg, "generation.stage_b_max_tokens", default=None)):
        logger.error("campaign v4 needs generation.stage_b_max_tokens set (pass "
                     "--overrides generation.stage_b_max_tokens=<N> or set it at "
                     "Stage A time); refusing to fall back to consolidate.max_tokens")
        return 2

    if args.group_size is None:
        args.group_size = int(OmegaConf.select(cfg, "consolidate.group_size",
                                               default=16) or 16)

    if OmegaConf.select(cfg, "consolidate.prompt_path") is None:
        OmegaConf.update(cfg, "consolidate.prompt_path",
                         "prompts/consolidate/v2_consolidate.txt", force_add=True)

    # -- load candidates ----------------------------------------------------
    by_service: dict[str, list[Candidate]] = defaultdict(list)
    with open(cand_path) as f:
        for line in f:
            if line.strip():
                c = Candidate(**json.loads(line))
                by_service[c.service_name].append(c)

    chunks_per_service: dict[str, int] = defaultdict(int)
    outcomes = run_dir / "chunk_outcomes.jsonl"
    if outcomes.exists():
        with open(outcomes) as f:
            for line in f:
                if line.strip():
                    chunks_per_service[json.loads(line)["service_name"]] += 1

    services = sorted(args.services or by_service)
    logger.info("consolidating %d service(s), %d candidates",
                len(services), sum(len(by_service[s]) for s in services))

    run_id = str(OmegaConf.select(cfg, "run_id", default=run_dir.name))
    con = StageBConsolidator(cfg, run_id)

    findings_path = run_dir / "findings.jsonl"
    fail_path = run_dir / "consolidation_failures.jsonl"

    # Per-service state, committed to disk after every service. Stage B on a full arm
    # takes longer than Stage A and can outlast a 24 h wall; without this, a job killed
    # at the wall loses every service it had already consolidated and the re-run starts
    # from zero.
    progress_path = run_dir / "stage_b_progress.jsonl"
    prior_reports: list[dict] = []
    prior_failures: list[dict] = []
    done: set[str] = set()
    if args.resume and progress_path.exists():
        with open(progress_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    prior_reports.append(rec["report"])
                    prior_failures.extend(rec.get("failures") or [])
                    done.add(rec["service_name"])
        logger.info("resuming: %d service(s) already consolidated, %d to go",
                    len(done), len([s for s in services if s not in done]))
    elif args.resume:
        logger.info("--resume given but no stage_b_progress.jsonl -- starting fresh")

    # v4 sidecar: every Stage B call, with its finish reason and token counts. On resume
    # it keeps the rows of services already committed; rows from a group that was cut
    # short are moved aside, not deleted, because they were paid for and are evidence.
    raw_path = run_dir / RAW_RESPONSES_B
    prior_raw: list[dict] = []
    # On any --resume, not only when some service is already done. With nothing done the
    # old code opened the file with "w" and truncated the records of the attempt being
    # resumed; now they are moved aside like every other uncommitted service's records.
    # This is also where the call records of a service left uncommitted by a transport
    # error go: it is not in `done`, so its rows are orphaned and it is retried.
    keep_raw = bool(args.resume and raw_path.exists())
    if keep_raw:
        rows = [json.loads(l) for l in raw_path.read_text().splitlines()
                if l.strip() and l.rstrip().endswith("}")]
        prior_raw = [r for r in rows if r.get("service_name") in done]
        orphans = [r for r in rows if r.get("service_name") not in done]
        if orphans:
            with open(run_dir / (RAW_RESPONSES_B + ".orphaned"), "a") as f:
                for r in orphans:
                    f.write(json.dumps(r) + "\n")
            logger.warning("resume: moved %d Stage B call record(s) of uncommitted "
                           "services to %s.orphaned", len(orphans), RAW_RESPONSES_B)
        with open(raw_path, "w") as f:
            for r in prior_raw:
                f.write(json.dumps(r) + "\n")

    # Services are consolidated in groups, not one at a time, because one service is not
    # enough prompts to fill the engine -- a level-0 service is a single pass, and a
    # single pass leaves a batching engine idle, which is what made Stage B 95% of this
    # campaign's wall clock while its Stage A finished in eleven minutes. The group is
    # also the checkpoint unit: results are committed after each one, so a job killed at
    # the wall loses at most one group and --resume picks up the rest.
    todo = [s for s in services if s not in done and by_service.get(s)]
    for service in services:
        if service not in done and not by_service.get(service):
            logger.warning("%s: no candidates, skipped", service)
    groups = [todo[i:i + args.group_size]
              for i in range(0, len(todo), args.group_size)]

    total = sum(int(r.get("n_findings") or 0) for r in prior_reports)
    n_done = len(done)
    # Services whose pass failed with a transport or other generation error. They are
    # not written to findings.jsonl or stage_b_progress.jsonl, so --resume retries them
    # (v3 committed them as done with zero findings and reported "stage_b complete").
    not_completed: list[dict] = []
    with open(findings_path, "a" if done else "w") as out, \
            open(progress_path, "a" if done else "w") as prog, \
            open(raw_path, "a" if (done or keep_raw) else "w") as rawf:
        for group in groups:
            # Written before the work, not after it. status.txt used to name only
            # finished services, so the one actually running -- the one a stalled job is
            # stuck on -- was the single service it never mentioned (#68).
            (run_dir / "status.txt").write_text(
                f"stage_b running: {n_done}/{len(services)} services done | "
                f"{total} findings | now: {len(group)} service(s) in one batch, "
                f"{group[0]} .. {group[-1]}\n")
            before = len(con.failures)
            before_raw = len(con.raw_records)
            results = con.consolidate_many(
                [(s, by_service[s], chunks_per_service.get(s, 0)) for s in group])

            # Attributed by the record's own service_name. A batched round interleaves
            # passes from every service in the group, so the slice boundaries that used
            # to separate one service's failures from the next no longer mean anything.
            per_service: dict[str, list[dict]] = defaultdict(list)
            for rec in con.failures[before:]:
                per_service[rec.get("service_name")].append(rec)

            for service, findings, report in results:
                if report.get("transport_errors"):
                    not_completed.append({
                        "service_name": service, "reason": "transport error",
                        "detail": report["transport_errors"],
                        "n_candidates": report["n_candidates"]})
                    logger.error("%s: not completed (transport error: %s); not recorded "
                                 "as done, --resume will retry it", service,
                                 report["transport_errors"][0][:300])
                    continue
                for fd in findings:
                    out.write(fd.model_dump_json() + "\n")
                total += len(findings)
                n_done += 1
                prog.write(json.dumps({
                    "service_name": service, "report": report,
                    "failures": per_service.get(service, [])}) + "\n")
                logger.info(
                    "[%d/%d] %-28s %3d candidates -> %2d findings  (level %d, "
                    "median title %.0f words)",
                    n_done, len(services), service[:28], report["n_candidates"],
                    len(findings), report["overflow_level"],
                    report["median_title_words"])
            for rec in con.raw_records[before_raw:]:
                rawf.write(sidecar_row(rec) + "\n")
            _commit(rawf)
            _commit(out)
            _commit(prog)
            (run_dir / "status.txt").write_text(
                f"stage_b running: {n_done}/{len(services)} services | "
                f"{total} findings\n")

    all_failures = prior_failures + con.failures
    unfinished = {r["service_name"] for r in not_completed}
    all_reports = prior_reports + [r for r in con.reports
                                   if r["service_name"] not in unfinished]

    # Written before the report so a cancelled or crashed run still leaves the raw
    # responses behind. Stage B's first failure -- eight of ten services silently
    # unparseable -- cost a whole GPU job to explain because nothing kept the responses.
    if all_failures:
        with open(fail_path, "w") as f:
            for rec in all_failures:
                f.write(json.dumps(rec) + "\n")
        logger.warning("%d consolidation pass(es) did not parse cleanly -- see %s",
                       len(all_failures), fail_path)
    elif fail_path.exists():
        # A clean run must not inherit the previous attempt's failures. This is not
        # hypothetical: the e4b pilot's third attempt reported
        # passes_that_did_not_parse=0 and V14 PASS while a 12-line failure file from
        # attempt 2 -- six CUDA OOMs and six truncations -- sat beside it, dated to the
        # older run. Anyone reading the directory rather than the report would have
        # concluded the clean run had lost 1,329 candidates. all_failures already folds
        # in prior_failures from stage_b_progress.jsonl, so if it is empty here then
        # nothing failed in this run *or* in the part of it being resumed, and the file
        # on disk can only be stale.
        fail_path.unlink()

    ok, message = verify_provenance(findings_path, cand_path)
    logger.info(message)

    n_cands = sum(len(v) for v in by_service.values())

    # Gate V14 -- candidate coverage. Scored in src/pipelines/stage_b.py, next to the
    # code that writes the failure records it reads, so the two cannot drift apart.
    v14 = score_v14(all_failures, n_cands)
    coverage_ok, coverage_msg = v14["pass"], v14["message"]
    (logger.info if coverage_ok else logger.error)(coverage_msg)
    if v14["partially_answered_passes"]:
        # A warning even when the gate passes: this is a real partial loss of unknown
        # size, and it must not be invisible just because it is not countable.
        logger.warning(
            "V14: a further %d pass(es) answered only partially, covering %d "
            "candidate(s); an unknown subset of those produced no finding",
            v14["partially_answered_passes"],
            v14["candidates_in_partially_answered_passes"])

    # Stamped separately from Stage A's: Stage B can be re-run days later, with
    # --model-config pointing at a different model, against candidates that are already
    # on disk. One provenance record for the directory would quietly describe only
    # whichever stage wrote it last.
    from src.utils.provenance import stamp
    # The cap recorded is the one Stage B sent (con.max_output_tokens), not the model
    # block's Stage A value, which is what v3's provenance_stage_b.json recorded.
    (run_dir / "provenance_stage_b.json").write_text(json.dumps(stamp(cfg, {
        "consolidate": str(OmegaConf.select(cfg, "consolidate.prompt_path", default="")),
    }, max_new_tokens=con.max_output_tokens,
       max_new_tokens_source=("generation.stage_b_max_tokens"
                              if OmegaConf.select(cfg, "generation.stage_b_max_tokens",
                                                  default=None)
                              else "consolidate.max_tokens")), indent=2))

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "consolidating_model": str(OmegaConf.select(cfg, "model.name", default="")),
        "consolidated_own_output": args.model_config is None,
        "prompt": str(OmegaConf.select(cfg, "consolidate.prompt_path", default="")),
        # len(all_reports), not len(services): with --resume the two agree, but with
        # --services they do not. Re-consolidating one service of a finished arm would
        # otherwise stamp "services": 1 on a report whose per_service list holds 61,
        # and every downstream per-service average would divide by the wrong number.
        "services": len(all_reports),
        "candidates_in": n_cands,
        "findings_out": total,
        "survival_rate": round(total / n_cands, 3) if n_cands else 0.0,
        "overflow_levels": {
            str(lv): sum(1 for r in all_reports if r["overflow_level"] == lv)
            for lv in (0, 1, 2)
        },
        "short_titles": sum(r["short_titles"] for r in all_reports),
        "quotes_verified": sum(r["quotes_verified"] for r in all_reports),
        "passes_that_did_not_parse": len(all_failures),
        # v4, additive: every call's finish reason and tokens, from the sidecar, so a
        # resumed run reports the whole run.
        "output_cap": con.max_output_tokens,
        "calls": summarise_calls(prior_raw + con.raw_records),
        "raw_responses_file": RAW_RESPONSES_B,
        "resumed": bool(done),
        "services_from_earlier_attempt": len(done),
        "v8_provenance": {"pass": ok, "message": message},
        "v14_candidate_coverage": v14,
        # v4, additive. Vendor safety blocks over the services in per_service. A blocked
        # extraction pass is split and retried down to one candidate; only a single
        # candidate that is still blocked is abandoned (consolidation_failures.jsonl).
        "blocks": {k: sum(int(r.get(k) or 0) for r in all_reports)
                   for k in ("blocked_passes", "blocked_passes_recovered",
                             "blocked_candidates_recovered",
                             "blocked_candidates_abandoned", "blocked_merge_passes")},
        # v4, additive. Services left uncommitted by a transport or generation error;
        # --resume retries exactly these.
        "not_completed": not_completed,
        "per_service": all_reports,
    }
    # Token spend, on the API path only (a no-op for every local provider). Stage B is
    # the smaller half of the bill but the larger half of the per-call output, so a cost
    # table built from Stage A alone understates it.
    _record_api_usage(report, getattr(con, "model", None), bool(done))
    (run_dir / "stage_b_report.json").write_text(json.dumps(report, indent=2))
    if not_completed:
        names = ", ".join(r["service_name"] for r in not_completed)
        (run_dir / "status.txt").write_text(
            f"stage_b incomplete: {len(not_completed)} service(s) not completed: "
            f"transport error ({names}) | {total} findings from {n_done} committed "
            f"service(s) | rerun with --resume\n")
    else:
        (run_dir / "status.txt").write_text(
            f"stage_b complete: {total} findings from {n_cands} candidates\n")

    summary = {k: v for k, v in report.items() if k != "per_service"}
    print(json.dumps(summary, indent=2))
    if not_completed:
        logger.error("%d service(s) not completed: transport error (%s); rerun with "
                     "--resume to retry exactly these", len(not_completed),
                     ", ".join(r["service_name"] for r in not_completed))
        return 3
    return 0 if (ok and coverage_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
