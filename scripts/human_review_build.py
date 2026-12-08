#!/usr/bin/env python3
"""Build the offline review decks for the rule v2.3 matcher.

    python scripts/human_review_build.py            # writes results/v4/human_review/

For each of two runs it writes one self-contained HTML file (no network, no external
files) that shows one card at a time:

  set_X_matches.html  every point that the matcher paired with at least one finding,
                      restricted to points present in the documents (the points counted
                      by summary.json `coverage_present_points`). A point with several
                      matched findings is shown once, with the matcher's best pair.
  set_X_missed.html   a seeded random sample of present points that the matcher left
                      unmatched, each with the finding of highest claim similarity.

The run behind each set letter is written only to KEY.json. The cards carry the
ToS;DR point, the finding, and the matcher's own evidence; nothing else.

"Best pair" for a point is the first pair under the matcher's own preference order
(`rank_key` in matcher_v2_lib.py): lowest tier, then more criteria met, then same passage,
then larger quote overlap, then higher claim similarity; ties by finding id.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matcher_v2_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/v4/human_review"
EXP = Path("DATA_ROOT/experiments_v4/zero_shot")
SPLIT_DIR = Path("data/evaluation_set")
RUNS = ["v4_31b-zs_1113_0113", "v4_31b-ft-tosdr_1113_1719"]
SUB = "gt_match_v2_3"
SEED = 20261114
N_MISSED = 60
FORMAT = "human_review_deck/1"


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def pretty_doc(doc_id: str, service: str) -> str:
    doc_id = str(doc_id or "")
    if not doc_id:
        return ""
    want = re.sub(r"[^a-z0-9]", "", service.lower())
    toks = doc_id.split("_")
    acc = ""
    for i, t in enumerate(toks[:-1]):            # drop the leading tokens that spell the service
        acc += re.sub(r"[^a-z0-9]", "", t.lower())
        if acc == want:
            toks = toks[i + 1:]
            break
        if not want.startswith(acc):
            break
    return " ".join(toks).strip()


def span_doc(span: object) -> str:
    s = "" if span is None or (isinstance(span, float) and pd.isna(span)) else str(span)
    m = re.match(r"^(.*):\d+-\d+$", s)
    return m.group(1) if m else ""


def b(x) -> bool:
    if isinstance(x, str):
        return x.strip().lower() == "true"
    return bool(x) and not (isinstance(x, float) and pd.isna(x))


def num(x, default=0.0) -> float:
    try:
        v = float(x)
        return default if pd.isna(v) else v
    except (TypeError, ValueError):
        return default


def pct(x) -> int:
    return round(100 * num(x))


_WORD = re.compile(r"\w+", re.UNICODE)


def _words(s: str) -> list[tuple[str, int, int]]:
    out = []
    for m in _WORD.finditer(s):
        w = unicodedata.normalize("NFKC", m.group(0)).lower()
        out.append((w, m.start(), m.end()))
    return out


def shared_ranges(a: str, other: str, n: int = 4) -> list[list[int]]:
    """Character ranges of `a` covered by runs of at least `n` consecutive words that also
    occur, in the same order, in `other` (case-insensitive). Deterministic and conservative."""
    wa, wb = _words(a), _words(other)
    if not wa or not wb:
        return []
    k = min(n, len(wa), len(wb))
    if k < 3:                     # one- or two-word quotes: nothing reliable to mark
        return []
    grams = {tuple(w for w, _, _ in wb[i:i + k]) for i in range(len(wb) - k + 1)}
    marked = [False] * len(wa)
    for i in range(len(wa) - k + 1):
        if tuple(w for w, _, _ in wa[i:i + k]) in grams:
            for j in range(i, i + k):
                marked[j] = True
    out: list[list[int]] = []
    for j, on in enumerate(marked):
        if not on:
            continue
        s, e = wa[j][1], wa[j][2]
        if out and j > 0 and marked[j - 1]:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def deck_hash(deck_id: str, kind: str, cards: list[dict]) -> str:
    blob = json.dumps({"deck_id": deck_id, "kind": kind, "cards": cards}, sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# "why" sentences, from the reason code and the stored criteria only
# --------------------------------------------------------------------------------------
def _cut(r) -> str:
    return f"{num(r['similarity_cutoff']):.2f}"


def _sim(r) -> str:
    return f"{num(r['similarity']):.2f}"


def _entail(r) -> str:
    parts = [k for k, col in (("title", "nli_title_label"), ("quote", "nli_quote_label"))
             if str(r.get(col, "")) == "entailment"]
    return " and ".join(parts)


def _meaning_both(r) -> str:
    return (f"the two claims are similar in meaning (score {_sim(r)}, cutoff {_cut(r)}), a language-inference "
            f"check reads the finding's {_entail(r) or 'text'} as implying the point, and each is the other's "
            f"most similar partner in this service")


def _position(r, fdoc: str, pdoc: str) -> str:
    fl, pl = b(r["finding_located"]), b(r["point_located"])
    if not fl and not pl:
        return "Neither quote could be found in the service's documents, so their position gives no evidence"
    if not pl:
        return "The point's quote could not be found in the service's documents, so position gives no evidence"
    if not fl:
        return "The finding's quote could not be found in the service's documents, so position gives no evidence"
    if not b(r["same_document"]):
        return f"The quotes are in different documents ({fdoc or '?'} and {pdoc or '?'})"
    oc = int(num(r["overlap_chars"]))
    if oc > 0:
        return (f"Both quotes are in the same document ({fdoc}) but share only {oc} characters "
                f"({pct(r['overlap_frac'])}% of the shorter quote)")
    gap = num(r.get("gap_chars"), -1)
    gap_s = f", about {int(gap):,} characters apart" if gap >= 0 else ""
    return f"Both quotes are in the same document ({fdoc}) but in different places{gap_s}"


def why_match(r, fdoc: str, pdoc: str) -> str:
    code = r["reason_code"]
    oc, a, l_ = int(num(r["overlap_chars"])), pct(r["overlap_frac"]), pct(r["overlap_frac_longer"])
    if code == "T1_SAME_PASSAGE":
        return (f"Both quotes are the same passage of the same document ({fdoc}): they share {oc} characters, "
                f"{a}% of the shorter quote and {l_}% of the longer one.")
    if code in ("T1_CONTAINED_PASSAGE_CONFIRMED", "T1_CONTAINED_PASSAGE"):
        first = (f"One quote lies inside the other in the same document ({fdoc}): the shared {oc} characters are "
                 f"{a}% of the shorter quote but only {l_}% of the longer one.")
        if code == "T1_CONTAINED_PASSAGE":
            return (first + f" No meaning check confirms it (similarity {_sim(r)}, cutoff {_cut(r)}), so the longer "
                            "quote may also cover other practices; check that both sides describe the same one.")
        checks = []
        if b(r["pass_similarity"]):
            checks.append(f"the claims are similar in meaning (score {_sim(r)}, cutoff {_cut(r)})")
        if b(r["pass_entailment"]):
            checks.append(f"a language-inference check reads the finding's {_entail(r) or 'text'} as implying the point")
        return first + " It is confirmed by meaning: " + " and ".join(checks) + "."
    if code in ("T2_SAME_DOCUMENT_SAME_CLAIM", "T3_OTHER_DOCUMENT_SAME_CLAIM", "T3_UNLOCATED_SAME_CLAIM"):
        return _position(r, fdoc, pdoc) + "; " + _meaning_both(r) + "."
    raise ValueError(f"not a match reason code: {code}")


def why_missed(r, fdoc: str, pdoc: str) -> str:
    sim_ok = b(r["pass_similarity"])
    ent = _entail(r)
    first = (f"The matcher did not pair these. Of all findings for this service, this one is the most similar "
             f"in meaning to the point (score {_sim(r)}, cutoff {_cut(r)}, "
             f"{'at or above' if sim_ok else 'below'} the cutoff).")
    ent_s = (f"the language-inference check holds for the finding's {ent}" if ent
             else "the language-inference check does not hold")
    close_s = ("they are each other's most similar partner" if b(r["pass_closest"])
               else "they are not each other's most similar partner")
    return f"{first} {_position(r, fdoc, pdoc)}; {ent_s}, and {close_s}."


# --------------------------------------------------------------------------------------
# cards
# --------------------------------------------------------------------------------------
_TAG_BITS = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,9}(?:\s[^<>]{0,80})?>|</?[A-Za-z][A-Za-z0-9]{0,9}\s*$|^\s*</?[A-Za-z][A-Za-z0-9]{0,9}(?=\s)")


def strip_tag_bits(q: str) -> str:
    """Leftover HTML tag fragments of the volunteers' quote ("</p", "<strong"), removed for display."""
    return "\n".join(_TAG_BITS.sub("", line).rstrip() for line in str(q).split("\n")).strip()


def point_side(p: dict, pdoc_id: str) -> dict:
    statement = p["summary"].strip()
    case = p["case_title"].strip()
    if L.norm(case) == L.norm(statement):
        case = ""
    if p["has_quote"]:
        quote, note = strip_tag_bits(p["quote"]), ""
    else:
        quote = "" if L.norm(p["text"]) == L.norm(statement) else p["text"]
        note = "The volunteers recorded no quote for this point."
    return {"statement": statement, "case_title": case, "quote": quote, "quote_note": note,
            "doc": pretty_doc(pdoc_id, p["service"]) or p["cite_label"], "grade": p["grade"]}


def finding_side(f: dict) -> dict:
    others = [q for q in f["quote_set"][1:] if L.norm(q) != L.norm(f["quote"])]
    return {"title": f["title"], "explanation": f["explanation"], "quote": f["quote"],
            "other_quotes": others, "doc": pretty_doc(f["doc_id"], f["service"]), "grade": f["grade"]}


def highlights(ps: dict, fs: dict) -> dict:
    fq_all = " \n ".join([fs["quote"]] + fs["other_quotes"])
    return {"p": shared_ranges(ps["quote"], fq_all) if ps["quote"] else [],
            "f": shared_ranges(fs["quote"], ps["quote"]) if ps["quote"] else [],
            "fo": [shared_ranges(q, ps["quote"]) if ps["quote"] else [] for q in fs["other_quotes"]]}


def load_points() -> tuple[list[dict], dict]:
    services = {L.norm_service(s) for s in json.loads((SPLIT_DIR / "services.json").read_text())["services"]}
    P = L.load_points(SPLIT_DIR / "test.parquet", SPLIT_DIR / "gt_staleness.csv", services)
    return P, {p["point_id"]: p for p in P}


def build_run(run: str, P: list[dict], Pi: dict, seed: int, n_missed: int) -> dict:
    rdir = EXP / run
    mdir = rdir / SUB
    summary = json.loads((mdir / "summary.json").read_text())
    F = L.load_findings(rdir)
    Fi = {f["finding_id"]: f for f in F}
    live = {p["point_id"] for p in P if p["doc_verdict"] not in L.UNCOMPARABLE}
    if len(live) != summary["n_points_present"]:
        raise SystemExit(f"{run}: {len(live)} present points, summary says {summary['n_points_present']}")

    M = pd.read_csv(mdir / "matches.csv")
    if len(M) != summary["many_to_one"]["n_pairs"]:
        raise SystemExit(f"{run}: matches.csv has {len(M)} rows, summary says {summary['many_to_one']['n_pairs']}")
    recs = M.to_dict("records")
    for r in recs:
        r["point_id"] = int(r["point_id"])
        r["tier"] = int(r["tier"])
        r["n_evidence"] = int(r["n_evidence"])
        r["pass_same_passage"] = b(r["pass_same_passage"])
        r["overlap_frac"] = num(r["overlap_frac"])
        r["similarity"] = num(r["similarity"])
    by_p: dict[int, list[dict]] = collections.defaultdict(list)
    for r in recs:
        by_p[r["point_id"]].append(r)
    covered = sorted(set(by_p) & live)
    if len(covered) != summary["many_to_one"]["points_covered_present"]:
        raise SystemExit(f"{run}: {len(covered)} covered present points, summary says "
                         f"{summary['many_to_one']['points_covered_present']}")

    problems: list[str] = []
    match_cards = []
    for k, pid in enumerate(covered, 1):
        rs = sorted(by_p[pid], key=lambda r: (L.rank_key(r), str(r["finding_id"])))
        r = rs[0]
        p, f = Pi[pid], Fi[str(r["finding_id"])]
        fdoc_id = span_doc(r.get("finding_span")) or f["doc_id"]
        pdoc_id = span_doc(r.get("point_span"))
        ps, fs = point_side(p, pdoc_id), finding_side(f)
        if not p["has_quote"]:
            problems.append(f"point {pid} ({p['service']}) has no quote; card {k}")
        match_cards.append({
            "card_id": f"m{k:03d}", "point_id": pid, "finding_id": f["finding_id"], "service": p["service"],
            "point": ps, "finding": fs, "hl": highlights(ps, fs),
            "matcher": {"tier": r["tier"], "reason_code": r["reason_code"],
                        "why": why_match(r, pretty_doc(fdoc_id, p["service"]), ps["doc"]),
                        "similarity": round(r["similarity"], 4),
                        "n_matched_findings": len(rs)},
        })

    # missed: present points without any match, nearest finding by claim similarity
    unmatched = sorted(live - set(by_p))
    up = pd.read_csv(mdir / "unmatched_points.csv")
    up_live = {int(x) for x in up.point_id} & live
    if set(unmatched) != up_live:
        raise SystemExit(f"{run}: unmatched present points disagree with unmatched_points.csv")
    A = pd.read_csv(mdir / "pairs_all.csv.gz")
    A["point_id"] = A["point_id"].astype(int)
    A = A[A.point_id.isin(set(unmatched))]
    if (A.decision == "match").any():
        raise SystemExit(f"{run}: a match among pairs of unmatched points")
    near = {}
    for pid, g in A.groupby("point_id"):
        g = g.sort_values(["similarity", "finding_id"], ascending=[False, True])
        near[int(pid)] = g.iloc[0].to_dict()
    no_pairs = [pid for pid in unmatched if pid not in near]
    if no_pairs:
        problems.append(f"{len(no_pairs)} unmatched present points have no scored pair: {no_pairs[:10]}")
    pool = [pid for pid in unmatched if pid in near]
    sample = sorted(random.Random(seed).sample(pool, min(n_missed, len(pool))))
    missed_cards = []
    for k, pid in enumerate(sample, 1):
        r = near[pid]
        p, f = Pi[pid], Fi[str(r["finding_id"])]
        fdoc_id = span_doc(r.get("finding_span")) or f["doc_id"]
        pdoc_id = span_doc(r.get("point_span"))
        ps, fs = point_side(p, pdoc_id), finding_side(f)
        missed_cards.append({
            "card_id": f"u{k:03d}", "point_id": pid, "finding_id": f["finding_id"], "service": p["service"],
            "point": ps, "finding": fs, "hl": highlights(ps, fs),
            "matcher": {"tier": None, "reason_code": str(r["reason_code"]),
                        "why": why_missed(r, pretty_doc(fdoc_id, p["service"]), ps["doc"]),
                        "similarity": round(num(r["similarity"]), 4), "n_matched_findings": 0},
        })
    for c in match_cards + missed_cards:
        if not c["finding"]["quote"].strip():
            problems.append(f"finding {c['finding_id']} has no quote (card {c['card_id']})")
        if not c["finding"]["explanation"].strip():
            problems.append(f"finding {c['finding_id']} has no explanation (card {c['card_id']})")
    return {"match_cards": match_cards, "missed_cards": missed_cards, "summary": summary,
            "n_present": len(live), "n_unmatched_present": len(unmatched),
            "n_pairs_matched_present": sum(len(by_p[p]) for p in covered),
            "problems": problems}


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------
def render(deck: dict) -> str:
    data = json.dumps(deck, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.replace("__TITLE__", html.escape(deck["title"]))
    return page.replace("__DECK_JSON__", data)


def make_deck(deck_id: str, kind: str, title: str, cards: list[dict], meta: dict) -> dict:
    return {"format": FORMAT, "deck_id": deck_id, "kind": kind, "title": title,
            "deck_hash": deck_hash(deck_id, kind, cards), "meta": meta, "cards": cards}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-missed", type=int, default=N_MISSED)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    order = list(RUNS)
    random.Random(args.seed).shuffle(order)          # which run is set A is not visible in the files
    P, Pi = load_points()
    key = {"what": "which run is behind each set letter; keep this file away from the person reviewing",
           "seed": args.seed, "matcher": f"rule v2.3 ({SUB})", "sets": {}}
    report = {}
    for letter, run in zip("AB", order):
        res = build_run(run, P, Pi, args.seed, args.n_missed)
        meta = {"set": letter, "n_points_present": res["n_present"],
                "n_unmatched_present": res["n_unmatched_present"],
                "similarity_cutoff": round(float(res["summary"]["similarity_cutoff"]), 4)}
        files = {}
        for kind, cards, title in (("matches", res["match_cards"], f"Set {letter}: check the matches"),
                                   ("missed", res["missed_cards"], f"Set {letter}: look for missed matches")):
            deck_id = f"set_{letter}_{kind}"
            deck = make_deck(deck_id, kind, title, cards, meta)
            path = out / f"{deck_id}.html"
            path.write_text(render(deck), encoding="utf-8")
            files[kind] = {"file": path.name, "deck_hash": deck["deck_hash"], "n_cards": len(cards),
                           "bytes": path.stat().st_size}
        key["sets"][letter] = {"run": run, "run_dir": str(EXP / run), "files": files,
                               "n_points_present": res["n_present"],
                               "matcher_points_covered_present": len(res["match_cards"]),
                               "matcher_pairs_on_present_points": res["n_pairs_matched_present"],
                               "n_unmatched_present": res["n_unmatched_present"]}
        report[letter] = res["problems"]
        print(f"set {letter} = {run}: matches {len(res['match_cards'])} cards "
              f"({res['n_pairs_matched_present']} matched pairs on present points), "
              f"missed {len(res['missed_cards'])} of {res['n_unmatched_present']} unmatched present points")
        for k, v in files.items():
            print(f"  {v['file']}: {v['bytes'] / 1024:.0f} KiB")
        for line in res["problems"]:
            print(f"  data: {line}")
    (out / "KEY.json").write_text(json.dumps(key, indent=1))
    print(f"written to {out}/")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>__TITLE__</title>
<style>
:root{
  --bg:#f6f5f2; --panel:#ffffff; --ink:#1d1d1f; --muted:#5d5d63; --line:#dcdad4;
  --accent:#2457c5; --accept:#1d7a3e; --decline:#b3261e; --unsure:#9a6700;
  --mark:#ffe58a; --markink:#1d1d1f; --soft:#eeece7; --warn-bg:#fde7e4; --warn-ink:#7a1a12;
  --g-good-bg:#e7f5ea; --g-good-line:#2e7d32; --g-good-pill:#2e7d32; --g-good-pillink:#ffffff;
  --g-neutral-bg:#eef0f3; --g-neutral-line:#6b7280; --g-neutral-pill:#4b5563; --g-neutral-pillink:#ffffff;
  --g-bad-bg:#fdecea; --g-bad-line:#d32f2f; --g-bad-pill:#c62828; --g-bad-pillink:#ffffff;
  --g-blocker-bg:#f3d0d0; --g-blocker-line:#7f1d1d; --g-blocker-pill:#7f1d1d; --g-blocker-pillink:#ffffff;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#16171a; --panel:#1f2024; --ink:#ececef; --muted:#a3a3ad; --line:#34353b;
    --accent:#7ea6ff; --accept:#5cc983; --decline:#ff8a80; --unsure:#e6b850;
    --mark:#6b5a12; --markink:#fff7d6; --soft:#2a2b30; --warn-bg:#4a1f1b; --warn-ink:#ffd9d4;
  --g-good-bg:#1c3324; --g-good-line:#5cc983; --g-good-pill:#5cc983; --g-good-pillink:#0f1a12;
  --g-neutral-bg:#2a2c31; --g-neutral-line:#9ca3af; --g-neutral-pill:#b8bec8; --g-neutral-pillink:#16171a;
  --g-bad-bg:#3a2020; --g-bad-line:#ff8a80; --g-bad-pill:#ff8a80; --g-bad-pillink:#2a0d0b;
  --g-blocker-bg:#4f1212; --g-blocker-line:#ff4d4d; --g-blocker-pill:#b71c1c; --g-blocker-pillink:#ffffff;
  }
}
:root[data-theme="dark"]{
  --bg:#16171a; --panel:#1f2024; --ink:#ececef; --muted:#a3a3ad; --line:#34353b;
  --accent:#7ea6ff; --accept:#5cc983; --decline:#ff8a80; --unsure:#e6b850;
  --mark:#6b5a12; --markink:#fff7d6; --soft:#2a2b30; --warn-bg:#4a1f1b; --warn-ink:#ffd9d4;
  --g-good-bg:#1c3324; --g-good-line:#5cc983; --g-good-pill:#5cc983; --g-good-pillink:#0f1a12;
  --g-neutral-bg:#2a2c31; --g-neutral-line:#9ca3af; --g-neutral-pill:#b8bec8; --g-neutral-pillink:#16171a;
  --g-bad-bg:#3a2020; --g-bad-line:#ff8a80; --g-bad-pill:#ff8a80; --g-bad-pillink:#2a0d0b;
  --g-blocker-bg:#4f1212; --g-blocker-line:#ff4d4d; --g-blocker-pill:#b71c1c; --g-blocker-pillink:#ffffff;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font:18px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:16px}
header{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;justify-content:space-between}
h1{font-size:22px;margin:0}
.tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button,select,input[type=text]{font:inherit;font-size:16px;color:var(--ink);background:var(--panel);
  border:1px solid var(--line);border-radius:8px;padding:6px 12px}
button{cursor:pointer}
button:hover{border-color:var(--accent)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--accent);outline-offset:1px}
label{font-size:16px;color:var(--muted)}
.warn{display:none;background:var(--warn-bg);color:var(--warn-ink);border-radius:8px;padding:10px 14px;margin:12px 0;font-size:16px}
details.help{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 16px;margin:12px 0;font-size:16px}
details.help summary{cursor:pointer;font-weight:600}
details.help li{margin:4px 0}
.bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:12px 0}
.progress{font-size:16px;color:var(--muted)}
.meter{height:6px;background:var(--soft);border-radius:3px;overflow:hidden;margin:4px 0 12px}
.meter>div{height:100%;background:var(--accent);width:0}
.question{font-size:20px;font-weight:600;margin:6px 0 10px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:820px){.cols{grid-template-columns:1fr}}
.side{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 18px;min-width:0}
.side h2{font-size:14px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
.side .main{font-size:20px;font-weight:600;margin:4px 0 8px;overflow-wrap:anywhere}
.side .sub{color:var(--muted);font-size:16px;margin:2px 0 8px}
.side p{margin:6px 0;overflow-wrap:anywhere}
.lbl{font-size:13px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin-top:12px}
blockquote{margin:4px 0 6px;padding:8px 12px;border-left:4px solid var(--line);background:var(--soft);
  border-radius:4px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:22em;overflow:auto}
mark{background:var(--mark);color:var(--markink);border-radius:2px;padding:0 1px}
.note-empty{color:var(--muted);font-style:italic}
.grade{margin:0 0 10px;font-size:16px;font-weight:600}
.pill{display:inline-block;padding:1px 12px;border-radius:999px;border:1px solid var(--line);font-weight:700}
.side.g-good{background:var(--g-good-bg);border-color:var(--g-good-line);border-left:6px solid var(--g-good-line)}
.side.g-neutral{background:var(--g-neutral-bg);border-color:var(--g-neutral-line);border-left:6px solid var(--g-neutral-line)}
.side.g-bad{background:var(--g-bad-bg);border-color:var(--g-bad-line);border-left:6px solid var(--g-bad-line)}
.side.g-blocker{background:var(--g-blocker-bg);border-color:var(--g-blocker-line);border-left:10px double var(--g-blocker-line)}
.g-good .pill{background:var(--g-good-pill);color:var(--g-good-pillink);border-color:var(--g-good-pill)}
.g-neutral .pill{background:var(--g-neutral-pill);color:var(--g-neutral-pillink);border-color:var(--g-neutral-pill)}
.g-bad .pill{background:var(--g-bad-pill);color:var(--g-bad-pillink);border-color:var(--g-bad-pill)}
.g-blocker .pill{background:var(--g-blocker-pill);color:var(--g-blocker-pillink);border-color:var(--g-blocker-pill)}
.cols.hide-grades .grade{display:none}
.cols.hide-grades .side{background:var(--panel);border:1px solid var(--line)}
.gradenote{font-size:16px;color:var(--muted);text-align:center;margin:10px 0 0}
.hide-gradenote{display:none}
.why{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 18px;margin-top:16px}
.why h2{font-size:14px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 4px}
.why .tag{font-size:14px;color:var(--muted)}
.decidebar{position:sticky;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:10px 0 8px;margin-top:16px;z-index:2}
.decide{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.decide button{font-size:18px;padding:10px 18px;border-width:2px}
.b-accept{border-color:var(--accept);color:var(--accept)}
.b-decline{border-color:var(--decline);color:var(--decline)}
.b-unsure{border-color:var(--unsure);color:var(--unsure)}
.b-accept.on{background:var(--accept);color:var(--panel)}
.b-decline.on{background:var(--decline);color:var(--panel)}
.b-unsure.on{background:var(--unsure);color:var(--panel)}
kbd{font:13px ui-monospace,Menlo,Consolas,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--soft)}
#note{flex:1 1 320px;min-width:200px}
.status{font-size:16px;color:var(--muted);margin-top:6px}
footer{font-size:14px;color:var(--muted);margin:20px 0 8px}
.empty{padding:40px;text-align:center;color:var(--muted)}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1 id="title"></h1>
  <div class="tools">
    <label for="name">Your name</label>
    <input type="text" id="name" size="14" autocomplete="off" placeholder="type once">
    <button id="export" title="Download your decisions as a JSON file">Export results</button>
    <button id="csv" title="Download your decisions as a CSV file">Download CSV</button>
    <button id="importBtn" title="Resume from an exported JSON file">Import results</button>
    <input type="file" id="importFile" accept=".json,application/json" hidden>
    <button id="theme" title="Switch light / dark">Theme</button>
  </div>
</header>
<div class="warn" id="warn"></div>
<details class="help" id="help" open>
  <summary>How to review (click to hide)</summary>
  <div id="helpBody"></div>
</details>
<div class="bar">
  <button id="prev" title="Previous card (left arrow)">&larr; Prev</button>
  <span id="pos" class="progress"></span>
  <button id="next" title="Next card (right arrow)">Next &rarr;</button>
  <button id="jump" title="Go to the first card without a decision (J)">Jump to first undecided</button>
  <label for="filter">Show</label>
  <select id="filter">
    <option value="all">all cards</option>
    <option value="undecided">only undecided</option>
    <option value="unsure">only unsure</option>
  </select>
  <button id="grades" title="Show or hide the two grades (G)">Hide grades</button>
  <span id="counts" class="progress"></span>
</div>
<div class="meter"><div id="meterFill"></div></div>
<main id="card"></main>
<footer>Keys: <kbd>A</kbd> accept, <kbd>D</kbd> decline, <kbd>U</kbd> unsure (or <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd>),
<kbd>&larr;</kbd> <kbd>&rarr;</kbd> move, <kbd>N</kbd> write a note (<kbd>Enter</kbd> to leave it), <kbd>G</kbd> grades,
<kbd>J</kbd> first undecided. Progress is saved in this browser automatically; use Export results to keep a copy or move to another computer.</footer>
</div>
<script type="application/json" id="deck-data">__DECK_JSON__</script>
<script>
(function(){
"use strict";
var DECK = JSON.parse(document.getElementById("deck-data").textContent);
var CARDS = DECK.cards;
var KIND = DECK.kind;
var KEY = "legal-lens-review:" + DECK.deck_id + ":" + DECK.deck_hash.slice(0, 16);
var THEME_KEY = "legal-lens-review:theme";
var LABEL = {accept: "Accept", decline: "Decline", unsure: "Unsure"};

var state = {name: "", idx: 0, filter: "all", grades: true, d: {}};
var storageOK = true;

function storeGet(k){ try { return window.localStorage.getItem(k); } catch (e) { storageOK = false; return null; } }
function storeSet(k, v){ try { window.localStorage.setItem(k, v); return true; } catch (e) { storageOK = false; showStorageWarning(); return false; } }
function probeStorage(){
  try { var t = KEY + ":probe"; window.localStorage.setItem(t, "1"); window.localStorage.removeItem(t); return true; }
  catch (e) { return false; }
}
function showStorageWarning(){
  var w = document.getElementById("warn");
  w.textContent = "Your browser is not letting this page save progress. Your decisions will be lost when you close or reload the page. Use “Export results” often, and “Import results” to continue later.";
  w.style.display = "block";
}
function save(){
  if (!storageOK) return;
  storeSet(KEY, JSON.stringify({v: 1, deck_hash: DECK.deck_hash, name: state.name, idx: state.idx,
    filter: state.filter, d: state.d}));
}
function load(){
  storageOK = probeStorage();
  if (!storageOK) { showStorageWarning(); return; }
  var raw = storeGet(KEY);
  if (!raw) return;
  try {
    var s = JSON.parse(raw);
    if (s && s.deck_hash === DECK.deck_hash) {
      state.name = s.name || ""; state.d = s.d || {};
      state.idx = Math.min(Math.max(0, s.idx | 0), CARDS.length - 1);
      state.filter = s.filter || "all";
    }
  } catch (e) { /* ignore a damaged entry */ }
}

function esc(s){
  return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function marked(text, ranges){
  text = String(text || "");
  if (!ranges || !ranges.length) return esc(text);
  var out = "", at = 0;
  for (var i = 0; i < ranges.length; i++) {
    var s = ranges[i][0], e = ranges[i][1];
    if (s < at || e <= s || e > text.length) continue;
    out += esc(text.slice(at, s)) + "<mark>" + esc(text.slice(s, e)) + "</mark>";
    at = e;
  }
  return out + esc(text.slice(at));
}

function decision(c){ var r = state.d[c.card_id]; return r && r.decision ? r.decision : null; }
function matchesFilter(c){
  var d = decision(c);
  if (state.filter === "undecided") return !d;
  if (state.filter === "unsure") return d === "unsure";
  return true;
}
function visible(){ var out = []; for (var i = 0; i < CARDS.length; i++) if (matchesFilter(CARDS[i])) out.push(i); return out; }

function helpHTML(){
  var common =
    "<p>Each card shows one point written by ToS;DR volunteers (left) and one finding that a language model wrote about the same service (right). " +
    "A <b>match</b> means both describe the same clause or the same practice of the service. Each side shows its own grade, coloured green (good), grey (neutral), red (bad) or dark red (blocker). " +
    "The decision is still only whether the two sides describe the same clause or practice: a different grade is not a reason to decline. Press <kbd>G</kbd> to hide the grades if you prefer.</p>";
  if (KIND === "missed") {
    return common +
      "<p>The matcher did <b>not</b> pair these two. The finding shown is the one closest in meaning to the point. The question is: <b>is this finding a real match that the matcher missed?</b></p>" +
      "<ul><li><b>Accept</b> (<kbd>A</kbd>): yes, it is the same clause or practice, so the matcher missed a real match. If one side is broader or narrower than the other but it is the same practice, accept.</li>" +
      "<li><b>Decline</b> (<kbd>D</kbd>): no, they are about different things. If they are about the same topic but say opposite things, decline and type <b>opposite</b> in the note.</li>" +
      "<li><b>Unsure</b> (<kbd>U</kbd>): you cannot tell. A short note helps.</li></ul>";
  }
  return common +
    "<p>The matcher, a fixed set of rules, paired these two. The box “Why the matcher paired these” says which rule fired. The question is: <b>is the match right?</b></p>" +
    "<ul><li><b>Accept</b> (<kbd>A</kbd>): same clause or same practice. If they describe the same practice at a different scope (one broader, one narrower), accept.</li>" +
    "<li><b>Decline</b> (<kbd>D</kbd>): not the same. If they are about the same topic but say opposite things (for example one says data is sold, the other says it is not), decline and type <b>opposite</b> in the note.</li>" +
    "<li><b>Unsure</b> (<kbd>U</kbd>): you cannot tell. A short note helps.</li></ul>" +
    "<p>Text that appears in both quotes is <mark>highlighted</mark>. After each decision the next card opens. Export your results when you are done and send the JSON file back.</p>";
}

var GRADES = {good: 1, neutral: 1, bad: 1, blocker: 1};
function gradeOf(g){ g = String(g || "").trim().toLowerCase(); return GRADES[g] ? g : null; }
function gradeHTML(who, g){ return '<div class="grade">' + who + ' grade: <span class="pill">' + esc(g || "no grade") + "</span></div>"; }
function sideClass(g){ return g ? "side g-" + g : "side"; }

function render(){
  var root = document.getElementById("card");
  var vis = visible();
  updateCounts();
  if (!CARDS.length) { root.innerHTML = '<div class="empty">This deck has no cards.</div>'; return; }
  if (!vis.length) {
    root.innerHTML = '<div class="empty">No card fits this filter. ' +
      (state.filter === "undecided" ? "Every card has a decision. Export your results." : "") + "</div>";
    document.getElementById("pos").textContent = "";
    return;
  }
  if (vis.indexOf(state.idx) < 0) {
    var nxt = vis.filter(function(i){ return i > state.idx; });
    state.idx = nxt.length ? nxt[0] : vis[vis.length - 1];
  }
  var c = CARDS[state.idx], p = c.point, f = c.finding, m = c.matcher, hl = c.hl || {};
  var rec = state.d[c.card_id] || {};
  var dec = rec.decision || null;
  document.getElementById("pos").textContent = "Card " + (state.idx + 1) + " of " + CARDS.length +
    (state.filter !== "all" ? " (" + (vis.indexOf(state.idx) + 1) + " of " + vis.length + " shown)" : "");

  var h = "";
  h += '<div class="question">' + (KIND === "missed" ? "Is this finding a real match that the matcher missed?" : "Is this match right?") + "</div>";
  var pg = gradeOf(p.grade), fg = gradeOf(f.grade);
  h += '<div class="cols' + (state.grades ? "" : " hide-grades") + '">';
  h += '<section class="' + sideClass(pg) + '">' + gradeHTML("Volunteers\u2019", pg) + "<h2>ToS;DR point</h2>";
  h += '<div class="sub">' + esc(c.service) + (p.doc ? " · " + esc(p.doc) : "") + "</div>";
  h += '<div class="main">' + esc(p.statement) + "</div>";
  if (p.case_title) h += '<div class="lbl">Case</div><p>' + esc(p.case_title) + "</p>";
  h += '<div class="lbl">Volunteers’ quote</div>';
  if (p.quote) h += "<blockquote>" + marked(p.quote, hl.p) + "</blockquote>";
  if (p.quote_note) h += '<p class="note-empty">' + esc(p.quote_note) + "</p>";
  h += "</section>";

  h += '<section class="' + sideClass(fg) + '">' + gradeHTML("Model\u2019s", fg) + "<h2>Model finding</h2>";
  h += '<div class="sub">' + esc(c.service) + (f.doc ? " · " + esc(f.doc) : "") + "</div>";
  h += '<div class="main">' + esc(f.title) + "</div>";
  if (f.explanation) h += '<div class="lbl">Explanation</div><p>' + esc(f.explanation) + "</p>";
  h += '<div class="lbl">Quote</div>';
  h += f.quote ? "<blockquote>" + marked(f.quote, hl.f) + "</blockquote>" : '<p class="note-empty">No quote.</p>';
  if (f.other_quotes && f.other_quotes.length) {
    h += '<div class="lbl">Other quotes this finding cites</div>';
    for (var i = 0; i < f.other_quotes.length; i++) h += "<blockquote>" + marked(f.other_quotes[i], (hl.fo || [])[i]) + "</blockquote>";
  }
  h += "</section></div>";
  h += '<div class="gradenote' + (state.grades ? "" : " hide-gradenote") + '">' +
    (pg && pg === fg ? "Same grade" : "Grades differ: volunteers " + (pg || "no grade") + ", model " + (fg || "no grade")) + "</div>";

  h += '<section class="why"><h2>' + (KIND === "missed" ? "What the matcher saw" : "Why the matcher paired these") + "</h2>";
  h += "<p>" + esc(m.why) + "</p>";
  if (KIND !== "missed") {
    h += '<div class="tag">Tier ' + esc(m.tier) + " · " + esc(m.reason_code) +
      (m.n_matched_findings > 1 ? " · the matcher paired " + m.n_matched_findings + " findings with this point; this is its best pair" : "") + "</div>";
  }
  h += "</section>";

  h += '<div class="decidebar"><div class="decide">';
  var acc = KIND === "missed" ? "Accept: real match" : "Accept: same";
  var dcl = KIND === "missed" ? "Decline: not a match" : "Decline: not the same";
  h += '<button class="b-accept' + (dec === "accept" ? " on" : "") + '" data-d="accept">' + acc + " <kbd>A</kbd></button>";
  h += '<button class="b-decline' + (dec === "decline" ? " on" : "") + '" data-d="decline">' + dcl + " <kbd>D</kbd></button>";
  h += '<button class="b-unsure' + (dec === "unsure" ? " on" : "") + '" data-d="unsure">Unsure <kbd>U</kbd></button>';
  h += '<input type="text" id="note" maxlength="300" placeholder="Optional note (N), e.g. opposite" value="' + esc(rec.note || "") + '">';
  h += "</div>";
  h += '<div class="status">' + (dec ? "Your decision: <b>" + LABEL[dec] + "</b>" : "No decision yet.") + "</div></div>";
  root.innerHTML = h;

  var btns = root.querySelectorAll(".decide button");
  for (var j = 0; j < btns.length; j++) btns[j].addEventListener("click", function(ev){ decide(ev.currentTarget.getAttribute("data-d")); });
  var note = document.getElementById("note");
  note.addEventListener("input", function(){ setNote(note.value); });
  note.addEventListener("keydown", function(ev){ if (ev.key === "Enter" || ev.key === "Escape") { ev.preventDefault(); note.blur(); } });
  document.getElementById("grades").textContent = state.grades ? "Hide grades" : "Show grades";
}

function updateCounts(){
  var n = {accept: 0, decline: 0, unsure: 0}, done = 0;
  for (var i = 0; i < CARDS.length; i++) { var d = decision(CARDS[i]); if (d) { n[d]++; done++; } }
  document.getElementById("counts").textContent = done + " of " + CARDS.length + " decided · " +
    n.accept + " accepted · " + n.decline + " declined · " + n.unsure + " unsure";
  document.getElementById("meterFill").style.width = (CARDS.length ? 100 * done / CARDS.length : 0) + "%";
}

function rec(c){ var r = state.d[c.card_id]; if (!r) { r = state.d[c.card_id] = {decision: null, note: "", t: null}; } return r; }
function decide(d){
  var c = CARDS[state.idx]; if (!c) return;
  var r = rec(c); r.decision = d; r.t = new Date().toISOString();
  save(); move(1, true);
}
function setNote(v){ var c = CARDS[state.idx]; if (!c) return; var r = rec(c); r.note = v; r.t = new Date().toISOString(); save(); }
function move(step, afterDecision){
  var vis = visible();
  if (!vis.length) { render(); return; }
  var cur = state.idx, target = null;
  if (step > 0) { for (var i = 0; i < vis.length; i++) if (vis[i] > cur) { target = vis[i]; break; } }
  else { for (var k = vis.length - 1; k >= 0; k--) if (vis[k] < cur) { target = vis[k]; break; } }
  if (target === null) target = afterDecision && vis.indexOf(cur) < 0 ? vis[vis.length - 1] : cur;
  state.idx = target; save(); render(); window.scrollTo(0, 0);
}
function jumpUndecided(){
  for (var i = 0; i < CARDS.length; i++) if (!decision(CARDS[i])) {
    if (state.filter === "unsure") { state.filter = "all"; document.getElementById("filter").value = "all"; }
    state.idx = i; save(); render(); return;
  }
  alert("Every card has a decision.");
}

function exportRows(){
  return CARDS.map(function(c){
    var r = state.d[c.card_id] || {};
    return {card_id: c.card_id, point_id: c.point_id, finding_id: c.finding_id,
            decision: r.decision || null, note: r.note || "", decided_at: r.t || null};
  });
}
function stamp(){ return new Date().toISOString(); }
function safeName(){ return (state.name || "anonymous").replace(/[^A-Za-z0-9_-]+/g, "_").slice(0, 40); }
function download(name, text, type){
  var blob = new Blob([text], {type: type});
  var url = URL.createObjectURL(blob);
  var a = document.createElement("a"); a.href = url; a.download = name;
  document.body.appendChild(a); a.click();
  setTimeout(function(){ URL.revokeObjectURL(url); a.remove(); }, 1000);
}
function exportJSON(){
  if (!state.name.trim() && !confirm("You have not typed your name at the top. Export anyway?")) return;
  var out = {format: "human_review_export/1", deck_id: DECK.deck_id, deck_hash: DECK.deck_hash,
             exported_at: stamp(), reviewer_name: state.name, n_cards: CARDS.length, cards: exportRows()};
  download(DECK.deck_id + "_results_" + safeName() + "_" + stamp().slice(0, 10) + ".json", JSON.stringify(out, null, 1), "application/json");
}
function csvCell(v){ v = v == null ? "" : String(v); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function exportCSV(){
  var head = ["deck_id", "deck_hash", "reviewer_name", "exported_at", "card_id", "point_id", "finding_id", "decision", "note", "decided_at"];
  var t = stamp();
  var lines = [head.join(",")].concat(exportRows().map(function(r){
    return [DECK.deck_id, DECK.deck_hash, state.name, t, r.card_id, r.point_id, r.finding_id, r.decision || "", r.note, r.decided_at || ""].map(csvCell).join(",");
  }));
  download(DECK.deck_id + "_results_" + safeName() + "_" + t.slice(0, 10) + ".csv", lines.join("\r\n") + "\r\n", "text/csv");
}
function importJSON(file){
  var fr = new FileReader();
  fr.onload = function(){
    var x;
    try { x = JSON.parse(fr.result); } catch (e) { alert("This file is not a results file (not valid JSON)."); return; }
    if (!x || x.deck_id !== DECK.deck_id) { alert("This file belongs to another deck (" + (x && x.deck_id) + "), not " + DECK.deck_id + "."); return; }
    if (x.deck_hash !== DECK.deck_hash) { alert("This file was made from a different version of this deck, so it cannot be loaded here."); return; }
    var byId = {}; CARDS.forEach(function(c){ byId[c.card_id] = c; });
    var n = 0, bad = 0;
    (x.cards || []).forEach(function(r){
      var c = byId[r.card_id];
      if (!c || String(c.point_id) !== String(r.point_id) || c.finding_id !== r.finding_id) { bad++; return; }
      if (!r.decision && !r.note) return;
      if (r.decision && !LABEL[r.decision]) { bad++; return; }
      state.d[c.card_id] = {decision: r.decision || null, note: r.note || "", t: r.decided_at || null};
      n++;
    });
    if (x.reviewer_name && !state.name) { state.name = x.reviewer_name; document.getElementById("name").value = state.name; }
    save(); render();
    alert("Loaded " + n + " cards from the file." + (bad ? " " + bad + " rows were skipped because they did not fit this deck." : ""));
  };
  fr.onerror = function(){ alert("The file could not be read."); };
  fr.readAsText(file);
}

function applyTheme(t){
  if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  else document.documentElement.removeAttribute("data-theme");
}
function toggleTheme(){
  var cur = document.documentElement.getAttribute("data-theme");
  if (!cur) cur = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  var t = cur === "dark" ? "light" : "dark";
  applyTheme(t); if (storageOK) storeSet(THEME_KEY, t);
}

function onKey(ev){
  var tag = (ev.target && ev.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "select" || tag === "textarea") return;
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  var k = ev.key;
  if (k === "ArrowRight") { ev.preventDefault(); move(1); }
  else if (k === "ArrowLeft") { ev.preventDefault(); move(-1); }
  else if (k === "a" || k === "A" || k === "1") decide("accept");
  else if (k === "d" || k === "D" || k === "2") decide("decline");
  else if (k === "u" || k === "U" || k === "3") decide("unsure");
  else if (k === "g" || k === "G") { state.grades = !state.grades; render(); }
  else if (k === "j" || k === "J") jumpUndecided();
  else if (k === "n" || k === "N") { var n = document.getElementById("note"); if (n) { ev.preventDefault(); n.focus(); } }
}

function init(){
  document.getElementById("title").textContent = DECK.title;
  document.getElementById("helpBody").innerHTML = helpHTML();
  load();
  var help = document.getElementById("help");
  if (Object.keys(state.d).length) help.removeAttribute("open");   // returning: keep the card in view
  var th = storageOK ? storeGet(THEME_KEY) : null; applyTheme(th);
  var nameEl = document.getElementById("name");
  nameEl.value = state.name;
  nameEl.addEventListener("input", function(){ state.name = nameEl.value; save(); });
  nameEl.addEventListener("keydown", function(ev){ if (ev.key === "Enter" || ev.key === "Escape") nameEl.blur(); });
  var fil = document.getElementById("filter");
  fil.value = state.filter;
  fil.addEventListener("change", function(){ state.filter = fil.value; save(); render(); fil.blur(); });
  document.getElementById("prev").addEventListener("click", function(){ move(-1); });
  document.getElementById("next").addEventListener("click", function(){ move(1); });
  document.getElementById("jump").addEventListener("click", jumpUndecided);
  document.getElementById("grades").addEventListener("click", function(){ state.grades = !state.grades; render(); });
  document.getElementById("export").addEventListener("click", exportJSON);
  document.getElementById("csv").addEventListener("click", exportCSV);
  var imp = document.getElementById("importFile");
  document.getElementById("importBtn").addEventListener("click", function(){ imp.value = ""; imp.click(); });
  imp.addEventListener("change", function(){ if (imp.files && imp.files[0]) importJSON(imp.files[0]); });
  document.getElementById("theme").addEventListener("click", toggleTheme);
  document.addEventListener("keydown", onKey);
  window.addEventListener("beforeunload", function(ev){
    if (!storageOK && Object.keys(state.d).length) { ev.preventDefault(); ev.returnValue = ""; }
  });
  render();
}
if (typeof window !== "undefined" && typeof document !== "undefined" && document.getElementById) init();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
