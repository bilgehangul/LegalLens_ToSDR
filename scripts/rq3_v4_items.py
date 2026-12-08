#!/usr/bin/env python3
"""Build the RQ3 v4 item tables for one spine run (CPU only, no model).

    python scripts/rq3_v4_items.py --arm zero_shot              # run dir from the config
    python scripts/rq3_v4_items.py --run-dir <dir> --out <dir>  # explicit

Writes, under `<acts_dir>/<arm>/items/` (or `--out`):

    candidates.jsonl  one row per Stage A candidate: its quote located in the chunk text
                      (raw character span), its Stage A grade, the findings that cite it,
                      and two pairings with ToS;DR points
                        inherited       a finding citing it is matched by the current
                                        matcher AND this candidate's own quote is the same
                                        clause as the point (S1 source, S2 secondary)
                        quote_anchored  this candidate's quote is the same clause as a live
                                        point of the service, with no matcher involved
                                        (S2 primary, S3 Stage A label)
    sentences.jsonl   one row per sentence of every chunk, with the candidates that quote it
                      and its selection class: matched / quoted_unmatched / not_quoted
    s1_pairs.jsonl    one row per same-clause matched pair (the S1 population), with the
                      parent candidate whose quote carries the pair
    summary.json      counts, and every row lost on the way with the reason

Every loss is counted and written. v3 lost 126 of 953 spans without writing why
(dump_finding_acts.py:254-264; log 9404327_interp.out).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402

UNCOMPARABLE = ("ABSENT", "NO LEGAL DOC")


# ---------------------------------------------------------------------------------------
# Loading a run
# ---------------------------------------------------------------------------------------

class ChunkRec:
    """Duck type for StageARunner.format_prompt."""

    def __init__(self, d: dict):
        self.chunk_id = d["chunk_id"]
        self.text = d.get("text", d.get("chunk_text", ""))
        self.service_name = d.get("service_name", "")
        self.document_type = d.get("document_type") or "document"
        self.doc_id = d.get("doc_id")
        self.chunk_index = d.get("chunk_index", 0)
        self.heading_path = d.get("heading_path") or []


def load_run_chunks(run_dir: Path, run_config: str | None,
                    chunks_jsonl: Path | None = None) -> dict[str, ChunkRec]:
    """Chunk text for every chunk of a run.

    Order of preference: an explicit jsonl (tests and fixtures), the run's own
    `reconstructed_traces.jsonl` (v3 runs carry one), and finally the pipeline's chunker
    re-run over the corpus and verified against the run's manifest
    (scripts/load_v2_chunks.load_chunks, which raises on any offset mismatch).
    """
    src = chunks_jsonl or (run_dir / "reconstructed_traces.jsonl")
    if src and Path(src).exists():
        man = {r["chunk_id"]: r for r in C.read_jsonl(run_dir / "chunk_manifest.jsonl")}
        out = {}
        for r in C.read_jsonl(src):
            m = man.get(r["chunk_id"], {})
            out[r["chunk_id"]] = ChunkRec({**m, **r})
        return out
    if not run_config:
        raise SystemExit("no chunk text: pass --chunks-jsonl or a run config")
    from load_v2_chunks import load_chunks
    ch = load_chunks(run_dir=run_dir, config=run_config)
    ch.pop("__report__", None)
    return {k: ChunkRec({"chunk_id": k, "text": c.text, "service_name": c.service_name,
                         "document_type": c.document_type, "doc_id": c.doc_id,
                         "chunk_index": c.chunk_index,
                         "heading_path": getattr(c, "heading_path", None)})
            for k, c in ch.items()}


def load_points(cfg: dict, services: set[str], tmp_dir: Path) -> list[dict]:
    """ToS;DR points of the run's services, via the matcher's own loader.

    The staleness tables listed in the config are merged on point_id into one csv first,
    because `load_gt` takes a single file.
    """
    import pandas as pd
    from match_findings_to_gt import load_gt
    g = cfg["gt"]
    stale = g["staleness"] if isinstance(g["staleness"], list) else [g["staleness"]]
    frames = [pd.read_csv(p) for p in stale if Path(p).exists()]
    merged = tmp_dir / "staleness_merged.csv"
    if frames:
        df = pd.concat(frames).drop_duplicates("point_id", keep="last")
        merged.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(merged, index=False)
    fields = tuple(x.strip() for x in str(g.get("claim_fields", "text,case_description"))
                   .split(",") if x.strip())
    return load_gt(Path(g["split"]), services, Path(g["evidence"]), merged, fields)


def load_rule_pairs(cfg: dict, run_dir: Path, finds: list[dict], points: list[dict]
                    ) -> tuple[list[dict], dict]:
    """Matches of the deterministic matcher rule v2.3 (`<run>/gt_match_v2_3/matches.csv`,
    many-to-one view, every row a match), in the column layout `build` expects.
    `tier` 1 is the same-passage tier and defines the same-clause subset."""
    import pandas as pd
    pr = cfg["pairing"]
    f_ = run_dir / pr.get("matches_dir", "gt_match_v2_3") / "matches.csv"
    d = pd.read_csv(f_)
    d = d[d.decision == "match"]
    fmap = {f["finding_id"]: f for f in finds}
    pmap = {str(p["point_id"]): p for p in points}
    out, info = [], collections.Counter()
    info["matches_file"] = str(f_)
    for r in d.to_dict("records"):
        pt, f = pmap.get(str(int(r["point_id"]))), fmap.get(str(r["finding_id"]))
        if pt is None:
            info["pair_point_not_in_split"] += 1
            continue
        if f is None:
            info["pair_finding_not_in_run"] += 1
            continue
        ptxt = str(pt.get("evidence_text") or "") or str(pt.get("text") or "")
        out.append({"f_finding_id": f["finding_id"], "g_point_id": pt["point_id"],
                    "g_polarity": pt["polarity"], "g_doc_verdict": pt["doc_verdict"],
                    "g_evidence_text": pt.get("evidence_text"), "g_text": pt.get("text"),
                    "clause_overlap": C.clause_overlap(str(f.get("evidence_quote") or ""), ptxt),
                    "tier": int(r["tier"]), "reason_code": r["reason_code"],
                    "in_one_to_one": bool(r["in_one_to_one"])})
        info["rule_pairs"] += 1
        info[f"rule_pairs_tier_{int(r['tier'])}"] += 1
    return out, dict(info)


def _ids(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v.strip():
        try:
            return [str(x) for x in json.loads(v.replace("'", '"'))]
        except json.JSONDecodeError:
            return [v]
    return []


def content_words(s: str) -> int:
    from match_findings_to_gt import _content_words
    return len(_content_words(s))


# ---------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------

def build(run_dir: Path, chunks: dict[str, ChunkRec], points: list[dict], cfg: dict,
          arm: str = "zero_shot") -> dict:
    thr = float(cfg["same_clause_min_overlap"])
    minw = int(cfg["min_quote_content_words"])
    s3 = cfg["s3"]
    losses = collections.Counter()

    cands = C.read_jsonl(run_dir / "candidates.jsonl")
    finds = C.read_jsonl(run_dir / "findings.jsonl")
    mdir = run_dir / cfg.get("matcher_dir", "gt_match")
    import pandas as pd
    pairing = (cfg.get("pairing") or {}).get("source", "matcher")
    pairing_meta: dict = {}
    ext = pairing == "matcher_v2_3"     # pairs given from outside the old matcher
    if pairing == "matcher_v2_3":
        pairs, pairing_meta = load_rule_pairs(cfg, run_dir, finds, points)
    else:
        pairs = (pd.read_csv(mdir / "matched_pairs.csv").to_dict("records")
                 if (mdir / "matched_pairs.csv").exists() else [])
    if not pairs:
        losses["no_matcher_output"] += 1

    pts_by_svc: dict[str, list[dict]] = collections.defaultdict(list)
    for p in points:
        if p["doc_verdict"] not in UNCOMPARABLE:
            pts_by_svc[p["service"]].append(p)

    def ptext(p: dict) -> str:
        return str(p.get("evidence_text") or p.get("g_evidence_text") or "") or \
            str(p.get("text") or p.get("g_text") or "")

    # findings citing each candidate, and matched findings
    cited_by: dict[str, list[dict]] = collections.defaultdict(list)
    for f in finds:
        for cid in _ids(f.get("source_candidate_ids")):
            cited_by[cid].append(f)
    matched_by_finding: dict[str, list[dict]] = collections.defaultdict(list)
    for p in pairs:
        matched_by_finding[str(p["f_finding_id"])].append(p)

    locators = {cid: C.Locator(ch.text) for cid, ch in chunks.items()}

    cand_rows: list[dict] = []
    for c in cands:
        ch = chunks.get(c.get("chunk_id"))
        q = str(c.get("evidence_quote") or "")
        row = {"candidate_id": c["candidate_id"], "chunk_id": c.get("chunk_id"),
               "doc_id": c.get("doc_id"), "service": C.norm_service(c.get("service_name")),
               "quote": q, "n_words": len(q.split()), "judgment": C.grade(c.get("judgment")),
               "title": c.get("title"), "topic": c.get("topic"),
               "category": c.get("category"), "span": None, "rel_position": None}
        if ch is None:
            losses["candidate_chunk_missing"] += 1
        else:
            frags = locators[ch.chunk_id].find_fragments(q)
            if frags is None:
                losses["candidate_quote_not_located"] += 1
            else:
                if len(frags) > 1:
                    losses["candidate_quote_located_by_fragments (kept)"] += 1
                row["span"] = [frags[0][0], frags[-1][1]]
                row["fragments"] = [list(f) for f in frags]
                row["rel_position"] = frags[0][0] / max(1, len(ch.text))
        fs = cited_by.get(c["candidate_id"], [])
        row["finding_ids"] = [f["finding_id"] for f in fs]
        row["finding_judgments"] = [C.grade(f.get("judgment")) for f in fs]
        row["in_findings"] = bool(fs)
        row["finding_matched"] = any(matched_by_finding.get(f["finding_id"]) for f in fs)

        # inherited pairing: through a matched finding, same clause at the candidate level
        best = None
        for f in fs:
            for p in matched_by_finding.get(f["finding_id"], []):
                if str(p.get("g_doc_verdict")) in UNCOMPARABLE:
                    continue
                ov = C.clause_overlap(q, ptext(p))
                if ov >= thr and (best is None or ov > best[0]):
                    best = (ov, p)
        row["inherited"] = (None if best is None else {
            "point_id": best[1].get("g_point_id"), "polarity": C.grade(best[1].get("g_polarity")),
            "overlap": round(best[0], 4), "finding_id": best[1].get("f_finding_id")})

        # quote-anchored pairing: no matcher, the candidate's own quote against live points
        best = None
        if content_words(q) >= minw:
            for p in pts_by_svc.get(row["service"], []):
                ov = C.clause_overlap(q, ptext(p))
                if ov >= thr and (best is None or ov > best[0]):
                    best = (ov, p)
        else:
            losses["candidate_quote_too_short_for_anchor"] += 1
        row["quote_anchored"] = (None if best is None else {
            "point_id": best[1].get("point_id"), "polarity": C.grade(best[1].get("polarity")),
            "overlap": round(best[0], 4)})
        row["dedupe_key"] = (f"{row['chunk_id']}:{row['span'][0]}-{row['span'][1]}"
                             if row["span"] else f"{row['chunk_id']}:q:"
                             + C.norm_with_map(q)[0])
        cand_rows.append(row)

    # ---- sentences --------------------------------------------------------------------
    by_chunk = collections.defaultdict(list)
    for r in cand_rows:
        if r["span"]:
            by_chunk[r["chunk_id"]].append(r)
    sent_rows: list[dict] = []
    for cid, ch in sorted(chunks.items()):
        spans = C.split_sentences(ch.text, min_words=int(s3["min_sentence_words"]))
        if s3.get("max_sentences_per_document"):
            spans = spans[: int(s3["max_sentences_per_document"])]
        cover = collections.defaultdict(list)
        for r in by_chunk.get(cid, []):
            hit: set[int] = set()
            for fr in (r.get("fragments") or [r["span"]]):
                hit.update(C.sentences_covered(tuple(fr), spans,
                                               float(s3["sentence_cover_share"])))
            for i in sorted(hit):
                cover[i].append(r)
        for i, sp in enumerate(spans):
            rs = cover.get(i, [])
            if any(r["quote_anchored"] for r in rs):
                cls = "matched"
            elif rs:
                cls = "quoted_unmatched"
            else:
                cls = "not_quoted"
            txt = ch.text[sp[0]:sp[1]]
            sent_rows.append({
                "sentence_id": f"{cid}:s{i}", "chunk_id": cid,
                "service": C.norm_service(ch.service_name), "span": list(sp),
                "text": txt, "n_words": len(txt.split()),
                "rel_position": sp[0] / max(1, len(ch.text)),
                "candidate_ids": [r["candidate_id"] for r in rs],
                "candidate_judgments": [r["judgment"] for r in rs],
                "category": rs[0]["category"] if rs else None,
                "sel_class": cls})

    # ---- ToS;DR points located in the documents (analysis J) ---------------------------
    sent_by_chunk = collections.defaultdict(list)
    for r in sent_rows:
        sent_by_chunk[r["chunk_id"]].append(r)
    matched_points = {str(p.get("g_point_id")) for p in pairs}
    point_rows: list[dict] = []
    for svc, pts in sorted(pts_by_svc.items()):
        svc_chunks = [c for c in chunks.values() if C.norm_service(c.service_name) == svc]
        for pt in pts:
            ev = ptext(pt)
            hit = None
            for ch in svc_chunks:
                fr = locators[ch.chunk_id].find_fragments(ev)
                if fr:
                    hit = (ch, fr)
                    break
            row = {"point_id": pt.get("point_id"), "service": svc,
                   "polarity": C.grade(pt.get("polarity")), "located": hit is not None,
                   "matched_by_matcher": str(pt.get("point_id")) in matched_points}
            if hit:
                ch, fr = hit
                srows = sent_by_chunk.get(ch.chunk_id, [])
                ids = set()
                for f in fr:
                    for i in C.sentences_covered(tuple(f), [tuple(r["span"]) for r in srows],
                                                 float(s3["sentence_cover_share"])):
                        ids.add(srows[i]["sentence_id"])
                row.update({"chunk_id": ch.chunk_id, "sentence_ids": sorted(ids),
                            "quoted_stage_a": any(r["candidate_ids"] for r in srows
                                                  if r["sentence_id"] in ids)})
            else:
                losses["point_evidence_not_located"] += 1
            point_rows.append(row)

    # ---- S1 pairs ---------------------------------------------------------------------
    cand_by_id = {r["candidate_id"]: r for r in cand_rows}
    fmap = {f["finding_id"]: f for f in finds}
    s1: list[dict] = []
    svc_chunks_all = collections.defaultdict(list)
    for ch in chunks.values():
        svc_chunks_all[C.norm_service(ch.service_name)].append(ch)

    def shown_span(f: dict):
        """(chunk_id, lo, hi) of the finding's SHOWN quote, or None. `quote_verified` is
        not used: it can be true when only an earlier-stage source quote is in the text."""
        q = str(f.get("evidence_quote") or "")
        own = [chunks[c] for c in _ids(f.get("source_chunk_ids")) if c in chunks]
        rest = [c for c in svc_chunks_all[C.norm_service(f.get("service_name"))]
                if c not in own]
        for ch in own + rest:
            fr = locators[ch.chunk_id].find_fragments(q)
            if fr:
                return ch.chunk_id, fr[0][0], fr[-1][1]
        return None

    shown = {f["finding_id"]: shown_span(f) for f in finds}
    n_shown_unlocated = sum(1 for v in shown.values() if v is None)
    for p in pairs:
        if not ext and float(p.get("clause_overlap") or 0) < thr:
            continue
        if str(p.get("g_doc_verdict")) in UNCOMPARABLE:
            losses["s1_pair_point_not_live"] += 1
            continue
        f = fmap.get(str(p["f_finding_id"]))
        if f is None:
            losses["s1_pair_finding_missing"] += 1
            continue
        sp = shown.get(f["finding_id"])
        if ext and sp is None:
            losses["s1_pair_finding_shown_quote_not_located"] += 1
            continue
        best = None
        for cid in _ids(f.get("source_candidate_ids")):
            r = cand_by_id.get(cid)
            if not r or not r["span"]:
                continue
            # under an external pairing the parent must sit on the finding's shown quote
            if ext and not (
                    r["chunk_id"] == sp[0]
                    and C.overlap_chars(tuple(r["span"]), (sp[1], sp[2])) > 0):
                continue
            ov = C.clause_overlap(r["quote"], ptext(p))
            if best is None or ov > best[0]:
                best = (ov, r)
        if best is None:
            losses["s1_pair_no_locatable_parent"] += 1
            continue
        s1.append({"finding_id": f["finding_id"], "point_id": p.get("g_point_id"),
                   "service": C.norm_service(f.get("service_name")),
                   "polarity": C.grade(p.get("g_polarity")),
                   "pair_overlap": float(p.get("clause_overlap") or 0),
                   "same_clause": (bool(p.get("tier") == 1) if pairing == "matcher_v2_3"
                                   else bool(float(p.get("clause_overlap") or 0) >= thr)),
                   "tier": p.get("tier"),
                   "candidate_id": best[1]["candidate_id"],
                   "candidate_overlap": round(best[0], 4),
                   "finding_judgment": C.grade(f.get("judgment")),
                   "candidate_judgment": best[1]["judgment"],
                   "quote": best[1]["quote"], "category": best[1]["category"]})

    n_same_clause = sum(1 for p in pairs if float(p.get("clause_overlap") or 0) >= thr
                        and str(p.get("g_doc_verdict")) not in UNCOMPARABLE)
    summary = {
        "run_dir": str(run_dir), "n_chunks": len(chunks), "n_candidates": len(cand_rows),
        "n_candidates_located": sum(1 for r in cand_rows if r["span"]),
        "n_findings": len(finds), "n_matched_pairs": len(pairs),
        "n_same_clause_pairs_live": n_same_clause, "n_s1_rows": len(s1),
        "n_inherited": sum(1 for r in cand_rows if r["inherited"]),
        "n_quote_anchored": sum(1 for r in cand_rows if r["quote_anchored"]),
        "n_sentences": len(sent_rows),
        "sentence_classes": C.class_counts(r["sel_class"] for r in sent_rows),
        "s1_polarity_counts": C.class_counts(r["polarity"] for r in s1),
        "anchored_polarity_counts": C.class_counts(
            r["quote_anchored"]["polarity"] for r in cand_rows if r["quote_anchored"]),
        "losses": dict(losses)}
    summary["pairing_source"] = pairing
    summary["pairing_info"] = pairing_meta
    summary["n_findings_shown_quote_not_located"] = n_shown_unlocated
    summary["n_s1_rows_same_clause"] = sum(1 for r in s1 if r["same_clause"])
    summary["n_s1_distinct_findings"] = len({r["finding_id"] for r in s1})
    summary["n_s1_distinct_candidates"] = len({r["candidate_id"] for r in s1})
    summary["points_located_by_group"] = C.class_counts(
        ("matched" if r["matched_by_matcher"] else
         "missed_quoted_stage_a" if r.get("quoted_stage_a") else "missed_not_quoted")
        for r in point_rows if r["located"])
    summary["n_points_live"] = len(point_rows)
    summary["n_points_located"] = sum(1 for r in point_rows if r["located"])
    return {"candidates": cand_rows, "sentences": sent_rows, "s1_pairs": s1,
            "points": point_rows, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--arm", default="zero_shot")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--chunks-jsonl", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    run = args.run_dir or cfg["runs"].get(args.arm)
    if not run:
        raise SystemExit(f"no run dir for arm {args.arm!r}: set rq3_v4.runs.{args.arm} "
                         "in the config or pass --run-dir")
    run_dir = Path(run)
    out = Path(args.out or Path(cfg["outputs"]["acts_dir"]) / args.arm / "items")
    import os
    os.chdir(C.REPO)
    chunks = load_run_chunks(run_dir, cfg.get("run_config"),
                             Path(args.chunks_jsonl) if args.chunks_jsonl else None)
    services = {C.norm_service(c.service_name) for c in chunks.values()}
    points = load_points(cfg, services, out)
    res = build(run_dir, chunks, points, cfg, args.arm)
    for k in ("candidates", "sentences", "s1_pairs", "points"):
        C.write_jsonl(out / f"{k}.jsonl", res[k])
    C.write_json(out / "summary.json", res["summary"])
    print(json.dumps(res["summary"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
