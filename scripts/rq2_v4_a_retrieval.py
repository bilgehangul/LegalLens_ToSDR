#!/usr/bin/env python3
"""Module A control 1: a text-only retrieval baseline for re-identification (CPU only).

    python scripts/rq2_v4_a_retrieval.py --arm e2b-zs --run-dir <v4 run dir> \
        [--services ALL_IN_RUN] [--out-root DIR] [--no-embed]

For every item module A interviews (same items, same exclusions, same document shown),
the baseline picks the one document sentence most similar to the finding's title, topic
and explanation (the quote is withheld, as in Q1), by two rankers:

  bm25    Okapi BM25 over content words (k1 1.5, b 0.75), IDF over the document's sentences
  minilm  cosine similarity of MiniLM embeddings (SCRATCH/models/minilm-l6-v2),
          the encoder of the RQ1 matcher

Each picked sentence is written as an answered Q1 row, so ``rq2_v4_analyze.py`` scores it
with exactly the same rules as the model's own answers. If the baseline re-identifies the
quote about as often as the model, Q1 shows that the finding text points to its clause,
not that the model can recover its own reasons (docs/v4/RELATED_WORK_NOTES_RQ2_RQ3.md, E1).

Output: ``<out_root>/A/<arm>/<run_id>/baseline_<ranker>/interviews.jsonl`` and
``contexts.json`` (context key -> document text) beside them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402
from rq2_v4_interview import _services  # noqa: E402


def query_of(item: dict) -> str:
    v = item["view"]
    return " ".join(str(v.get(k) or "") for k in ("title", "topic", "explanation"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--services", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--protocols", default=None)
    ap.add_argument("--no-embed", action="store_true", help="BM25 only (tests)")
    args = ap.parse_args(argv)

    cfg = C.load_config(ROOT / args.config)
    run_dir = args.run_dir.resolve()
    services = _services(cfg, args.services)
    base = Path(args.out_root or cfg["out_root"]) / "A" / args.arm / run_dir.name
    contexts = C.build_contexts(run_dir)
    rankers = ["bm25"] + ([] if args.no_embed else ["minilm"])
    protocols = args.protocols.split(",") if args.protocols else list(cfg["protocols"])
    ctx_text: dict[str, str] = {}
    ctx_sents: dict[str, list[str]] = {}
    ctx_emb: dict = {}
    templates = C.load_templates(cfg)
    sc = cfg["scoring"]
    rows = {r: [] for r in rankers}
    for p in protocols:
        items, _ = C.build_items(run_dir, p, contexts, services)
        for it in items:
            key = it["context_key"]
            if key not in ctx_text:
                ctx_text[key] = "\n\n".join(contexts[c]["text"]
                                            for c in it["context_chunk_ids"])
            text = ctx_text[key]
            # Sentences and their embeddings are computed once per document shown, not
            # once per item (docs/v4/CHANGELOG.md, entry 109).
            if key not in ctx_sents:
                ss = [text[a:b].strip() for a, b in C.sentence_spans(text)]
                ctx_sents[key] = [s for s in ss if len(s.split()) >= 3] or [text]
                if "minilm" in rankers:
                    ctx_emb[key] = C.embed(ctx_sents[key])
            sents = ctx_sents[key]
            q = query_of(it)
            lc = C.leak_check(C.render(C.Q1, it, contexts, templates),
                              list(it["accepted_quotes"].values()),
                              int(sc["leak_min_quote_chars"]),
                              float(sc["near_leak_token_share"]))
            picks = {"bm25": max(range(len(sents)),
                                 key=lambda i, sc=C.bm25_rank(q, sents): sc[i])}
            if "minilm" in rankers:
                sims = ctx_emb[key] @ C.embed([q])[0]
                picks["minilm"] = int(sims.argmax())
            for r in rankers:
                rows[r].append({
                    "arm": args.arm, "run_id": run_dir.name, "protocol": p,
                    "item_id": it["item_id"], "service_name": it["service_name"],
                    "grade": it["grade"], "question_id": C.Q1,
                    "n_distinct_quotes": it["n_distinct_quotes"],
                    "kept_quote": it["kept_quote"], "accepted_quotes": it["accepted_quotes"],
                    "accepted_in_context": it["accepted_in_context"],
                    "context_key": key, "answer_raw": sents[picks[r]],
                    "near_leak": lc["near_leak"], "near_leak_share": lc["near_leak_share"],
                    "outcome": "answered", "finish_reason": None, "logprobs": None,
                    "baseline": r})
    for r in rankers:
        d = base / f"baseline_{r}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "interviews.jsonl", "w") as fh:
            for row in rows[r]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        (d / "contexts.json").write_text(json.dumps(ctx_text, ensure_ascii=False))
        print(f"{r}: {len(rows[r])} rows -> {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
