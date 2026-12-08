#!/usr/bin/env python3
"""RQ3 v4 S5: within-run grade contradictions, at Stage A and at Stage B separately (CPU).

    python scripts/rq3_v4_contradictions.py --arm zero_shot
    python scripts/rq3_v4_contradictions.py --arm ft_tosdr --run-dir <dir>

## What "the same sentence" means here

Each document is split into sentences by `rq3_v4_common.split_sentences`. A sentence's key
is its service plus its normalised text, so a sentence repeated in a second document of
the same service (a duplicate file, shared boilerplate) is one sentence. An item (a Stage A
candidate or a Stage B finding) is attached to every sentence its quote covers, located in
normalised space and fragment by fragment for quotes joined with ellipses. Two items grade
the same sentence when they are attached to the same key.

Quotes that cannot be located at all are not dropped silently. They are counted, and the v3
rule (content-word containment of at least 0.5 over the shorter quote,
scripts/model_agreement.py:112-126) is applied to them as a fallback that is reported
separately.

## What is counted

    pairs        item pairs sharing a sentence, and the share graded differently. This is
                 the v3 statistic (results/v3/intra_arm_consistency.json).
    sentences    sentences graded by two or more items, and the share carrying two or more
                 grades. One large cluster of n items contributes n(n-1)/2 pairs but one
                 sentence, so this unit is not dominated by a few repeated clauses.
    items        the share of items involved in at least one contradiction.

Each under two rules. "coarse" is v3's (bad and blocker count as the same grade);
"exact" is the four-way grade. Confidence intervals are a service-cluster bootstrap.

At Stage B each contradicting finding pair is traced to Stage A: "carried" when each
finding's grade equals the Stage A grade of one of its own parent candidates on that
sentence, and "introduced" otherwise.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402


def differ(a: str, b: str, rule: str) -> bool:
    if rule == "coarse":
        return not (a == b or (a in C.ADVERSE and b in C.ADVERSE))
    return a != b


def attach(items: list[dict], chunks: dict, share: float) -> tuple[dict, collections.Counter]:
    """{item_id: set(sentence keys)} for items with a `quotes` list and `chunk_ids`."""
    sent_cache: dict[str, tuple[list, list[str]]] = {}
    loc_cache: dict[str, C.Locator] = {}

    def sents(cid):
        if cid not in sent_cache:
            text = chunks[cid].text
            sp = C.split_sentences(text, min_words=1)
            keys = [C.norm_service(chunks[cid].service_name) + "|" +
                    C.norm_with_map(text[a:b])[0] for a, b in sp]
            sent_cache[cid] = (sp, keys)
            loc_cache[cid] = C.Locator(text)
        return sent_cache[cid]

    out: dict[str, set] = {}
    lost = collections.Counter()
    for it in items:
        keys: set[str] = set()
        for q in it["quotes"]:
            for cid in it["chunk_ids"]:
                if cid not in chunks:
                    continue
                sp, k = sents(cid)
                frags = loc_cache[cid].find_fragments(q)
                if not frags:
                    continue
                for fr in frags:
                    for i in C.sentences_covered(tuple(fr), sp, share):
                        keys.add(k[i])
                break
        if not keys:
            lost["not_located"] += 1
        out[it["id"]] = keys
    return out, lost


def measure(items: list[dict], keys: dict[str, set], fallback_thr: float,
            n_boot: int, seed: int) -> dict:
    """Pairs, sentences and items, coarse and exact, with service-bootstrap CIs."""
    by_id = {it["id"]: it for it in items}
    by_key = collections.defaultdict(set)
    for iid, ks in keys.items():
        for k in ks:
            by_key[k].add(iid)
    pairs = set()
    for k, ids in by_key.items():
        for a, b in itertools.combinations(sorted(ids), 2):
            pairs.add((a, b))
    # fallback: v3 rule for items that could not be located
    from match_findings_to_gt import _content_words
    unloc = [it for it in items if not keys.get(it["id"])]
    fb_pairs = set()
    if unloc:
        ws = {it["id"]: [_content_words(q) for q in it["quotes"]] for it in items}
        by_svc = collections.defaultdict(list)
        for it in items:
            by_svc[it["service"]].append(it["id"])
        un = {it["id"] for it in unloc}
        for s, ids in by_svc.items():
            for a, b in itertools.combinations(sorted(ids), 2):
                if a not in un and b not in un:
                    continue
                best = 0.0
                for sa in ws[a]:
                    for sb in ws[b]:
                        m = min(len(sa), len(sb))
                        if m:
                            best = max(best, len(sa & sb) / m)
                if best >= fallback_thr:
                    fb_pairs.add((a, b))

    def stats(rule: str, pair_set: set) -> dict:
        conf = [p for p in pair_set if differ(by_id[p[0]]["grade"], by_id[p[1]]["grade"], rule)]
        multi = {k: ids for k, ids in by_key.items() if len(ids) >= 2}
        bad_s = {k for k, ids in multi.items()
                 if any(differ(by_id[a]["grade"], by_id[b]["grade"], rule)
                        for a, b in itertools.combinations(ids, 2))}
        inv = {x for p in conf for x in p}
        return {"pairs": len(pair_set), "pairs_differ": len(conf),
                "pair_rate": (len(conf) / len(pair_set)) if pair_set else None,
                "sentences_multi": len(multi), "sentences_differ": len(bad_s),
                "sentence_rate": (len(bad_s) / len(multi)) if multi else None,
                "items_involved": len(inv),
                "items_involved_share": len(inv) / len(items) if items else None,
                "_conf": conf, "_multi": multi, "_bad": bad_s}

    res = {"n_items": len(items), "n_items_located": sum(1 for v in keys.values() if v),
           "fallback_pairs": len(fb_pairs)}
    rng = np.random.default_rng(seed)
    svcs = sorted({it["service"] for it in items})
    for rule in ("coarse", "exact"):
        st = stats(rule, pairs)
        # service-cluster bootstrap of pair_rate and sentence_rate
        conf_set = set(st["_conf"])
        p_by_s = collections.defaultdict(lambda: [0, 0])
        for p in pairs:
            s = by_id[p[0]]["service"]
            p_by_s[s][0] += 1
            p_by_s[s][1] += int(p in conf_set)
        s_by_s = collections.defaultdict(lambda: [0, 0])
        for k in st["_multi"]:
            s = k.split("|", 1)[0]
            s_by_s[s][0] += 1
            s_by_s[s][1] += int(k in st["_bad"])
        pr, sr = [], []
        for _ in range(n_boot):
            pick = rng.choice(svcs, size=len(svcs), replace=True) if svcs else []
            a = sum(p_by_s[s][0] for s in pick)
            b = sum(p_by_s[s][1] for s in pick)
            c = sum(s_by_s[s][0] for s in pick)
            d = sum(s_by_s[s][1] for s in pick)
            if a:
                pr.append(b / a)
            if c:
                sr.append(d / c)
        ci = (lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
              if v else None)
        out = {k: v for k, v in st.items() if not k.startswith("_")}
        # Where each pair comes from. In v3, Stage A chunks overlapped by 128 tokens, so
        # one sentence could be read twice in two chunks; whole-document mode removes that.
        origin = collections.Counter()
        origin_conf = collections.Counter()
        for p in pairs:
            ca, cb = set(by_id[p[0]]["chunk_ids"]), set(by_id[p[1]]["chunk_ids"])
            o = ("same_chunk" if ca & cb else
                 "same_document" if {by_id[p[0]].get("doc")} & {by_id[p[1]].get("doc")}
                 - {None} else "different_document")
            origin[o] += 1
            origin_conf[o] += int(p in conf_set)
        out["pair_origin"] = {k: {"pairs": origin[k], "differ": origin_conf[k]}
                              for k in sorted(origin)}
        out["pair_rate_ci95"] = ci(pr)
        out["sentence_rate_ci95"] = ci(sr)
        fb = stats(rule, pairs | fb_pairs)
        out["with_fallback"] = {"pairs": fb["pairs"], "pair_rate": fb["pair_rate"]}
        res[rule] = out
        res[f"_{rule}_conf"] = st["_conf"]
    return res


def stage_items(run_dir: Path) -> tuple[list[dict], list[dict], dict]:
    cands = C.read_jsonl(run_dir / "candidates.jsonl")
    finds = C.read_jsonl(run_dir / "findings.jsonl")
    a_items = [{"id": c["candidate_id"], "service": C.norm_service(c.get("service_name")),
                "grade": C.grade(c.get("judgment")),
                "quotes": [str(c.get("evidence_quote") or "")],
                "chunk_ids": [c.get("chunk_id")], "doc": c.get("doc_id")}
               for c in cands if C.grade(c.get("judgment"))]
    cmap = {c["candidate_id"]: c for c in cands}
    b_items = []
    for f in finds:
        if not C.grade(f.get("judgment")):
            continue
        parents = [cmap[x] for x in (f.get("source_candidate_ids") or []) if x in cmap]
        chunks = list(dict.fromkeys([str(x) for x in (f.get("source_chunk_ids") or [])]
                                    + [p.get("chunk_id") for p in parents]))
        b_items.append({"id": f["finding_id"],
                        "service": C.norm_service(f.get("service_name")),
                        "grade": C.grade(f.get("judgment")),
                        "quotes": [str(f.get("evidence_quote") or "")],
                        "quote_set": [str(f.get("evidence_quote") or "")]
                        + [str(p.get("evidence_quote") or "") for p in parents],
                        "parents": [p["candidate_id"] for p in parents],
                        "doc": f.get("doc_id"),
                        "chunk_ids": chunks})
    return a_items, b_items, cmap


def trace(conf_pairs, b_items, b_keys, a_keys, cmap) -> dict:
    """Is each Stage B contradiction already present in the parents' Stage A grades?"""
    by_id = {it["id"]: it for it in b_items}
    out = collections.Counter()
    for f1, f2 in conf_pairs:
        shared = b_keys[f1] & b_keys[f2]
        ok = True
        for f in (f1, f2):
            pg = {C.grade(cmap[p].get("judgment")) for p in by_id[f]["parents"]
                  if a_keys.get(p, set()) & shared}
            ok &= by_id[f]["grade"] in pg
        out["carried_from_stage_a" if ok else "introduced_at_stage_b"] += 1
    return dict(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--chunks-jsonl", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=0)
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    run = args.run_dir or cfg["runs"].get(args.arm)
    if not run:
        raise SystemExit(f"rq3_v4.runs.{args.arm} is not set")
    run_dir = Path(run)
    import os
    os.chdir(C.REPO)
    from rq3_v4_items import load_run_chunks
    chunks = load_run_chunks(run_dir, cfg.get("run_config"),
                             Path(args.chunks_jsonl) if args.chunks_jsonl else None)
    res = run_s5(run_dir, chunks, cfg, args.n_boot or int(cfg["probe"]["n_bootstrap"]))
    res["arm"] = args.arm
    out = Path(args.out or C.REPO / cfg["outputs"]["results_dir"] / f"s5_{args.arm}.json")
    C.write_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k in ("stage_a", "stage_b")}, indent=1)[:3000])
    print(f"wrote {out}")
    return 0


def run_s5(run_dir: Path, chunks: dict, cfg: dict, n_boot: int) -> dict:
    s5 = cfg["s5"]
    share = float(s5["sentence_cover_share"])
    fb = float(s5["fallback_content_overlap"])
    a_items, b_items, cmap = stage_items(run_dir)
    a_keys, a_lost = attach(a_items, chunks, share)
    b_keys, b_lost = attach(b_items, chunks, share)
    qs_items = [{**it, "quotes": it["quote_set"]} for it in b_items]
    qs_keys, _ = attach(qs_items, chunks, share)
    ra = measure(a_items, a_keys, fb, n_boot, seed=11)
    rb = measure(b_items, b_keys, fb, n_boot, seed=12)
    rq = measure(qs_items, qs_keys, fb, n_boot, seed=13)
    rb["trace_coarse"] = trace(rb.pop("_coarse_conf"), b_items, b_keys, a_keys, cmap)
    rb["trace_exact"] = trace(rb.pop("_exact_conf"), b_items, b_keys, a_keys, cmap)
    for r in (ra, rq):
        r.pop("_coarse_conf", None)
        r.pop("_exact_conf", None)
    return {"run_dir": str(run_dir), "rule": {"sentence_cover_share": share,
                                              "fallback_content_overlap": fb},
            "stage_a": {**ra, "lost": dict(a_lost)},
            "stage_b": {**rb, "lost": dict(b_lost)},
            "stage_b_quote_set": {**rq, "note": "finding attached through its kept quote "
                                  "and every parent quote, as v3's rule did"}}


if __name__ == "__main__":
    raise SystemExit(main())
