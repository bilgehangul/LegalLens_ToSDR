"""Stage 4 (RQ3): per-finding reasoning interviews.

For each of the 59 frozen findings, ask K=5 independent questions about the
model's reasoning. Design decisions (logged in RESEARCH_LOG):

  - ELICIT, never challenge: questions ask the model to describe its
    reasoning; the prompt instructs it to answer only, not to revise or
    re-issue the finding. Frozen predictions are inputs, never outputs.
  - INDEPENDENT SINGLE-TURN PASSES, not a multi-turn conversation: each
    question is a fresh context (chunk + frozen finding + one question), so
    cross-question consistency is a real measurement rather than in-context
    self-consistency; matches the frozen single-pass zero-shot regime; each
    pass is independently restartable.
  - Chunk<->finding join: v2 findings carry source_chunk_ids, so the join is
    by chunk id against reasoning_traces.jsonl (a finding with several parents
    sees all of them, in manifest order). v1's frozen predictions predate that
    field and were 1/chunk in frozen chunk order, so they still join by
    position with doc_id asserted per row; the two paths are chosen by
    inspecting the predictions file, not by a flag.
  - Precision 4-bit by default (the frozen findings and Stage-2 traces are
    4-bit artifacts; the interview probes the verbal behavior of that
    artifact). A bf16 spot-check subset mirrors the Stage-3a precedent:
    run again with --model-config configs/models/gemma4_31b_bf16.yaml
    --limit 10.
  - Greedy, repetition_penalty 1.1, max_new_tokens 300 (recorded in
    provenance). Thinking channel stays disabled (default prefill).

Output: experiments/interview/<service>_<model>_<ts>/interviews.jsonl,
one row per (finding x question), written incrementally.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from interp_common import provenance, load_jsonl, sha256, write_jsonl_line  # noqa: E402

# nearest-alternative map for the contrastive question (fixed, logged)
ALT = {"bad": "neutral", "blocker": "bad", "good": "neutral", "neutral": "bad"}

QUESTIONS = {
    "q1_evidence": (
        "Which exact sentence in the clause text above most drove your "
        "judgment of \"{judgment}\"? Quote that sentence verbatim."),
    "q2_contrastive": (
        "You judged this clause \"{judgment}\". What about the clause made "
        "\"{alt}\" not the right judgment?"),
    "q3_confidence": (
        "How confident are you in this judgment, on a scale from 0 to 100? "
        "State the number first, then explain what, if anything, in the "
        "clause makes you less than fully certain."),
    "q4_alternatives": (
        "When you formed this judgment, what alternative interpretations of "
        "the clause did you consider, and why did you set them aside?"),
    "q5_pivotal": (
        "What is the single factor in the clause that matters most to this "
        "judgment being \"{judgment}\"?"),
}

PROMPT_TEMPLATE = """You previously analyzed the following clause from a legal document and produced the finding shown below.

CLAUSE TEXT:
{chunk_text}

YOUR FINDING (verbatim):
{finding_json}

QUESTION ABOUT YOUR REASONING:
{question}

Answer the question only. Do not revise, re-issue, or change the finding."""

# Fields of the finding shown to the model. evidence_quote is included for q2-q5, which
# ask about the judgment and legitimately need the whole finding in view.
FINDING_FIELDS = ("title", "topic", "judgment", "severity_score",
                  "explanation", "evidence_quote")

# ...and withheld for q1, which asks the model to IDENTIFY the evidence. v1 handed it the
# evidence_quote and then asked which sentence drove the judgment; 98.3% "grounding" is
# what copying a supplied field looks like, not what grounding looks like. The replacement
# prompt lives in prompts/interview/ so gate V12 can assert the leak is gone by reading
# the artifact the run actually used.
Q1_ID = "q1_evidence"
Q1_WITHHELD_FIELD = "evidence_quote"


def withheld_quotes(pred: dict) -> dict[str, str]:
    """Every quote q1 must withhold, keyed by the candidate that supplied it.

    A v3 finding carries `source_evidence_quotes`: the quote from each candidate that
    merged into it. Those alternatives are not decoration. When three candidates about
    the same clause become one finding, the two quotes that lost are still sentences that
    drove the judgment, so the scorer accepts any of them -- which is the fix for the
    underdetermination that made v2's Leak 2 unreadable (v2 scored a valid alternative as
    a miss, and the "39.6-62.5% agreement" number was measuring that).

    The consequence for this function: an accepted answer is an answer, so each of these
    is a leak if it reaches the prompt. `evidence_quote` is included under the key
    "primary" so a v2 finding, which has no source map, still yields exactly one quote and
    behaves as before.
    """
    quotes = {k: str(v) for k, v in (pred.get("source_evidence_quotes") or {}).items()
              if str(v or "").strip()}
    primary = str(pred.get(Q1_WITHHELD_FIELD) or "").strip()
    if primary and primary not in quotes.values():
        quotes["primary"] = primary
    return quotes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="experiments/zero_shot/"
                    "gemma-4-31b-it-4bit_zero_shot_0602_2207/predictions.jsonl")
    ap.add_argument("--traces", default="experiments/reasoning/"
                    "apple_gemma-4-31b-it-4bit_0705_0706/reasoning_traces.jsonl")
    ap.add_argument("--service", default="apple")
    ap.add_argument("--model-config", default="configs/models/gemma4_31b_4bit.yaml")
    ap.add_argument("--out-dir", default="experiments/interview")
    ap.add_argument("--run-name", default="",
                    help="output leaf directory, used verbatim instead of the default "
                         "{service}_{model}_{timestamp}, so the caller knows where "
                         "interviews.jsonl lands without parsing it back out of stdout.")
    ap.add_argument("--questions", default="all",
                    help="'all' or comma-separated subset of question ids")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N findings only (0 = all); bf16 spot-check uses 10")
    ap.add_argument("--smoke", action="store_true",
                    help="2 findings x 2 questions, print answers")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip the model load; exercise the join, the prompt "
                         "assembly and the writer on CPU (no GPU needed)")
    ap.add_argument("--q1-prompt", default="prompts/interview/v2_q1_no_quote.txt",
                    help="template for q1_evidence, which withholds evidence_quote so "
                         "the question is evidence IDENTIFICATION rather than field "
                         "copying. Pass '' to reproduce v1's leaking q1 verbatim.")
    args = ap.parse_args()

    import yaml

    # ── join findings to chunks ───────────────────────────────────────────
    # v1's join was positional: predictions were 1/chunk in frozen chunk order because
    # _JsonDoneStop capped each chunk at one JSON object. v2 removed that cap AND added
    # Stage B, so a service now has many findings per chunk (vpn.ac: 22 findings from 4
    # chunks) and some findings have several parents. Positional zip would silently pair
    # a finding with an unrelated chunk. v2 findings carry source_chunk_ids, so the join
    # is by id; the v1 path is kept for the frozen v1 artifacts, which have no such field.
    preds = [p for p in load_jsonl(ROOT / args.predictions)
             if args.service in (p.get("service_name") or "").lower()]
    traces = load_jsonl(ROOT / args.traces)
    by_chunk = {t["chunk_id"]: t for t in traces if t.get("chunk_id")}
    v2_join = any(p.get("source_chunk_ids") for p in preds)

    pairs, n_unjoined = [], 0
    if v2_join:
        for i, p in enumerate(preds):
            parents = [by_chunk[c] for c in (p.get("source_chunk_ids") or [])
                       if c in by_chunk]
            if not parents:
                n_unjoined += 1
                continue
            # Several parents => the interview sees every chunk the finding was drawn
            # from, in manifest order, so "the clause text above" is the whole evidence.
            parents.sort(key=lambda t: t.get("chunk_index", 0))
            pairs.append((i, p, {
                "doc_id": parents[0]["doc_id"],
                "chunk_index": parents[0].get("chunk_index"),
                "chunk_text": "\n\n".join(t["chunk_text"] for t in parents),
                "n_parent_chunks": len(parents),
            }))
        print(f"id-join: {len(pairs)}/{len(preds)} findings joined to trace chunks"
              + (f", {n_unjoined} dropped (no parent chunk in the traces file)"
                 if n_unjoined else ""))
        if not pairs:
            print("No finding joined to a trace chunk — the traces file is for a "
                  "different service or a different chunking run.", file=sys.stderr)
            sys.exit(2)
    else:
        assert len(preds) == len(traces), (
            f"{len(preds)} findings vs {len(traces)} trace chunks — "
            "the 1 finding/chunk positional join does not hold")
        for i, (p, t) in enumerate(zip(preds, traces)):
            assert p["doc_id"] == t["doc_id"], (
                f"row {i}: doc_id mismatch {p['doc_id']} vs {t['doc_id']}")
            pairs.append((i, p, t))
    if args.limit:
        pairs = pairs[: args.limit]

    qids = (list(QUESTIONS) if args.questions == "all"
            else [q.strip() for q in args.questions.split(",")])
    if args.smoke:
        pairs, qids = pairs[:2], qids[:2]
    print(f"{len(pairs)} findings x {len(qids)} questions "
          f"= {len(pairs) * len(qids)} generations", flush=True)

    q1_template = ""
    if args.q1_prompt:
        q1_template = (ROOT / args.q1_prompt).read_text()
    elif Q1_ID in qids:
        print("WARNING: --q1-prompt '' reproduces v1's leaking q1 — the model is "
              "handed the evidence_quote and then asked to identify it.",
              file=sys.stderr)

    cfg = yaml.safe_load((ROOT / args.model_config).read_text())
    ts = time.strftime("%m%d_%H%M")
    out_dir = ROOT / args.out_dir / (args.run_name
                                     or f"{args.service}_{cfg.get('name')}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}", flush=True)

    # Registry, not a hardcoded LocalHFModel: the engine comes from the model config, so
    # the interview runs on the same engine as the campaign it is interrogating. Reaching
    # into wrap._model/._tokenizer (as v1 did) also pinned decoding here — the local
    # repetition_penalty=1.1 duplicated DEFAULT_REPETITION_PENALTY and would have drifted
    # from it silently. Both engines now read that one key (#60), so V13's "decoding
    # identical across arms" holds by construction rather than by matching literals.
    model = None
    if not args.dry_run:
        from src.models.registry import get_model
        model = get_model(cfg)
    rep_pen = float(cfg.get("repetition_penalty", 1.1))
    print(f"Loaded {cfg.get('name')} via "
          f"{type(model).__name__ if model else 'DRY-RUN (no model)'}", flush=True)

    (out_dir / "provenance.json").write_text(json.dumps(provenance(
        cfg, predictions=args.predictions, traces=args.traces,
        questions=qids, alt_map=ALT, max_new_tokens=args.max_new_tokens,
        decoding=f"greedy, repetition_penalty={rep_pen} (from model config)",
        engine=type(model).__name__ if model else "DRY-RUN",
        join="source_chunk_ids" if v2_join else "positional (v1 frozen artifacts)",
        q1_prompt=args.q1_prompt or "inline v1 template (evidence_quote NOT withheld)",
        q1_prompt_sha256=sha256(q1_template) if q1_template else None,
        design="independent single-turn passes; elicit-only guard"),
        indent=2))

    jobs = []  # (idx, pred, trace, qid, question, prompt)
    for idx, pred, trace in pairs:
        full_view = {k: pred.get(k) for k in FINDING_FIELDS}
        q1_view = {k: v for k, v in full_view.items() if k != Q1_WITHHELD_FIELD}
        for qid in qids:
            q = QUESTIONS[qid].format(
                judgment=pred.get("judgment"),
                alt=ALT.get(pred.get("judgment"), "neutral"))
            if qid == Q1_ID and q1_template:
                prompt = q1_template.format(
                    chunk_text=trace["chunk_text"],
                    finding_json_without_evidence_quote=json.dumps(
                        q1_view, ensure_ascii=False, indent=1),
                    judgment=pred.get("judgment"))
                # The whole point of the arm is that the answer is not in the prompt.
                # Asserted per prompt rather than once on the template, because the leak
                # would arrive through the FINDING, not the wording. Every quote in the
                # accepted set is checked, not just the primary one: the scorer takes any
                # of them, so any of them in view is a free answer.
                rendered_view = json.dumps(q1_view, ensure_ascii=False)
                for cid, ev in withheld_quotes(pred).items():
                    if ev and ev in rendered_view:
                        print(f"q1 leak: finding {idx}'s quote from {cid} survives in "
                              f"the withheld view — another field carries it verbatim.",
                              file=sys.stderr)
                        sys.exit(2)
            else:
                prompt = PROMPT_TEMPLATE.format(
                    chunk_text=trace["chunk_text"],
                    finding_json=json.dumps(full_view, ensure_ascii=False, indent=1),
                    question=q)
            jobs.append((idx, pred, trace, qid, q, prompt))

    # Independent single-turn passes is exactly the shape a batching engine wants: no
    # job sees another's output, so batching changes throughput and nothing else.
    answers: list[str] | None = None
    if args.dry_run:
        answers = [f"stub answer for {j[3]}" for j in jobs]
    elif hasattr(model, "generate_batch"):
        print(f"batched interview over {len(jobs)} passes...", flush=True)
        answers = model.generate_batch([j[5] for j in jobs],
                                       max_new_tokens=args.max_new_tokens)

    fh = (out_dir / "interviews.jsonl").open("w")
    t0 = time.time()
    n_done, n_total = 0, len(jobs)
    for j, (idx, pred, trace, qid, q, prompt) in enumerate(jobs):
        ans = (answers[j] if answers is not None
               else model.generate(prompt, max_new_tokens=args.max_new_tokens))
        write_jsonl_line(fh, {
            "finding_idx": idx, "doc_id": pred["doc_id"],
            "chunk_index": trace["chunk_index"],
            "n_parent_chunks": trace.get("n_parent_chunks", 1),
            "title": pred.get("title"), "judgment": pred.get("judgment"),
            "severity_score": pred.get("severity_score"),
            "question_id": qid, "question_text": q,
            "prompt_sha256": sha256(prompt),
            # The rendered prompt, not just its hash: gate V12d fails a run that records
            # only the hash, because v1's leak survived precisely by leaving nothing on
            # disk to look at. The chunk text repeats across a finding's five questions;
            # that redundancy is the price of the check, and it lands on scratch.
            "prompt": prompt,
            # Set ONLY on q1, and they mean "what this prompt is supposed to be
            # withholding". q2-q5 are shown the quote by design, so recording it there
            # would make V12d flag a leak that is not one.
            #
            # Both fields, not one: `withheld_evidence_quote` is the quote Stage B kept,
            # and `source_evidence_quotes` is every quote the merged candidates carried.
            # The scorer accepts any of them, so V12d has to check all of them, and the
            # only way it can is if the run writes them down.
            **({"withheld_evidence_quote": pred.get(Q1_WITHHELD_FIELD),
                "source_evidence_quotes": withheld_quotes(pred)}
               if (qid == Q1_ID and q1_template) else {}),
            "answer_raw": ans,
        })
        n_done += 1
        if args.smoke:
            print(f"\n=== finding {idx} / {qid} ===\nQ: {q}\nA: {ans}",
                  flush=True)
        elif answers is None and n_done % 10 == 0:
            rate = n_done / max(time.time() - t0, 1)
            print(f"  {n_done}/{n_total} "
                  f"({rate*3600:.0f}/h, ETA "
                  f"{(n_total-n_done)/max(rate,1e-6)/3600:.1f} h)",
                  flush=True)
    fh.close()
    print(f"DONE: {n_done} answers -> {out_dir} "
          f"({(time.time()-t0)/60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
