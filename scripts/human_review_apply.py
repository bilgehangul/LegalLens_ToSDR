#!/usr/bin/env python3
"""Read exported review files and summarise them.

    python scripts/human_review_apply.py results/v4/human_review/returned/*.json

Each export names its deck (set_A_matches, set_B_missed, ...) and the hash of the deck it
was made from. The deck is read back from the HTML file in the review folder, its hash is
recomputed, and an export whose hash differs is refused. Several exports of the same deck
are merged card by card; the decision with the later time stamp wins.

Writes <review dir>/summary.json and <review dir>/SUMMARY.md. Per run (the set letter is
resolved through KEY.json): cards decided, accepted, declined, unsure; the share of the
matcher's matches that were accepted (accepted / (accepted + declined), unsure left out)
with a 95% Wilson interval, by tier and by reason code; the share of sampled unmatched
points judged to be real matches; and coverage and grade agreement recomputed on the
accepted matches only.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import human_review_build as B  # noqa: E402
import matcher_v2_lib as L  # noqa: E402

DECISIONS = ("accept", "decline", "unsure")
_DECK_RE = re.compile(r'<script type="application/json" id="deck-data">(.*?)</script>', re.S)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None, float | None]:
    if n <= 0:
        return None, None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, mid - half), min(1.0, mid + half)


def share(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "share": p, "ci95_low": lo, "ci95_high": hi}


def read_deck(path: Path) -> dict:
    m = _DECK_RE.search(path.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"{path}: no embedded deck")
    deck = json.loads(m.group(1))
    h = B.deck_hash(deck["deck_id"], deck["kind"], deck["cards"])
    if h != deck["deck_hash"]:
        raise SystemExit(f"{path}: the embedded deck does not match its own hash (file edited?)")
    return deck


def merge_exports(paths: list[Path], decks: dict[str, dict]) -> dict[str, dict]:
    """deck_id -> {"names": set, "files": [...], "cards": {card_id: row}}"""
    out: dict[str, dict] = {}
    for path in paths:
        x = json.loads(Path(path).read_text(encoding="utf-8"))
        did = x.get("deck_id")
        if did not in decks:
            raise SystemExit(f"{path}: unknown deck {did!r}")
        deck = decks[did]
        if x.get("deck_hash") != deck["deck_hash"]:
            raise SystemExit(f"{path}: deck hash {str(x.get('deck_hash'))[:12]} does not match "
                             f"{did}.html ({deck['deck_hash'][:12]}); the export belongs to another version")
        by_id = {c["card_id"]: c for c in deck["cards"]}
        slot = out.setdefault(did, {"names": set(), "files": [], "cards": {}})
        slot["names"].add(str(x.get("reviewer_name") or "").strip())
        slot["files"].append(str(path))
        for r in x.get("cards", []):
            c = by_id.get(r.get("card_id"))
            if c is None or str(c["point_id"]) != str(r.get("point_id")) or c["finding_id"] != r.get("finding_id"):
                raise SystemExit(f"{path}: row {r.get('card_id')} does not fit deck {did}")
            d = r.get("decision")
            if d is not None and d not in DECISIONS:
                raise SystemExit(f"{path}: unknown decision {d!r} on {r.get('card_id')}")
            if d is None and not r.get("note"):
                continue
            old = slot["cards"].get(c["card_id"])
            t_new, t_old = str(r.get("decided_at") or x.get("exported_at") or ""), str((old or {}).get("_t") or "")
            if old is None or t_new >= t_old:
                slot["cards"][c["card_id"]] = {"decision": d, "note": str(r.get("note") or ""), "_t": t_new}
    return out


def counts(rows: list[dict]) -> dict:
    c = collections.Counter(r["decision"] for r in rows if r["decision"])
    return {"decided": sum(c.values()), "accepted": c["accept"], "declined": c["decline"], "unsure": c["unsure"]}


def agreement(cards: list[dict]) -> dict:
    n = len(cards)
    if not n:
        return {"n": 0, "exact": None, "coarse": None, "kappa_coarse": None}
    fg = [c["finding"]["grade"] for c in cards]
    pg = [c["point"]["grade"] for c in cards]
    cf, cp = [L.COARSE.get(x) for x in fg], [L.COARSE.get(x) for x in pg]
    return {"n": n, "exact": sum(a == b for a, b in zip(fg, pg)) / n,
            "coarse": sum(a == b for a, b in zip(cf, cp)) / n, "kappa_coarse": L.kappa(cf, cp)}


def summarise_matches(deck: dict, got: dict | None) -> dict:
    cards = deck["cards"]
    dec = (got or {}).get("cards", {})
    rows = [{"card": c, "decision": (dec.get(c["card_id"]) or {}).get("decision"),
             "note": (dec.get(c["card_id"]) or {}).get("note", "")} for c in cards]
    out = {"n_cards": len(cards), **counts(rows)}
    acc = [r for r in rows if r["decision"] == "accept"]
    dcl = [r for r in rows if r["decision"] == "decline"]
    out["share_accepted"] = share(len(acc), len(acc) + len(dcl))
    out["notes_opposite"] = sum("opposite" in r["note"].lower() for r in rows)
    for key, fn in (("by_tier", lambda c: str(c["matcher"]["tier"])),
                    ("by_reason_code", lambda c: c["matcher"]["reason_code"])):
        groups: dict[str, list] = collections.defaultdict(list)
        for r in rows:
            groups[fn(r["card"])].append(r)
        out[key] = {}
        for g, rs in sorted(groups.items()):
            k = sum(r["decision"] == "accept" for r in rs)
            n = k + sum(r["decision"] == "decline" for r in rs)
            out[key][g] = {"n_cards": len(rs), **counts(rs), "share_accepted": share(k, n)}
    n_present = deck["meta"]["n_points_present"]
    out["coverage_present_points"] = {
        "matcher": len(cards) / n_present,
        "accepted_only": len(acc) / n_present,
        "n_points_present": n_present,
        "note": "accepted_only counts a point as covered when its card was accepted; undecided and unsure "
                "cards count as not covered, so it is a floor until every card is decided",
    }
    out["grade_agreement"] = {"matcher_all_cards": agreement(cards),
                              "accepted_only": agreement([r["card"] for r in acc])}
    return out


def summarise_missed(deck: dict, got: dict | None) -> dict:
    cards = deck["cards"]
    dec = (got or {}).get("cards", {})
    rows = [{"card": c, "decision": (dec.get(c["card_id"]) or {}).get("decision"),
             "note": (dec.get(c["card_id"]) or {}).get("note", "")} for c in cards]
    out = {"n_cards": len(cards), **counts(rows),
           "n_unmatched_present": deck["meta"]["n_unmatched_present"]}
    k = out["accepted"]
    out["share_real_match"] = share(k, k + out["declined"])
    out["notes_opposite"] = sum("opposite" in r["note"].lower() for r in rows)
    return out


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def fmt_share(s: dict) -> str:
    if not s["n"]:
        return "n/a (none decided)"
    return f"{pct(s['share'])} ({s['k']}/{s['n']}; 95% CI {pct(s['ci95_low'])} to {pct(s['ci95_high'])})"


def write_md(summary: dict, path: Path) -> None:
    lines = ["# Review of the matcher's matches", "",
             f"Made {summary['generated_at']} from {len(summary['inputs'])} export file(s). "
             "Shares of accepted matches leave out cards marked unsure.", ""]
    for letter, s in summary["sets"].items():
        lines += [f"## Set {letter}: `{s['run']}`", ""]
        m = s.get("matches")
        if m:
            lines += [f"**Matches deck** ({m['n_cards']} cards, one per covered present point): "
                      f"{m['decided']} decided, {m['accepted']} accepted, {m['declined']} declined, {m['unsure']} unsure"
                      f" ({m['notes_opposite']} with the note \"opposite\").", "",
                      f"- Matches accepted: {fmt_share(m['share_accepted'])}",
                      f"- Coverage of present points: matcher {pct(m['coverage_present_points']['matcher'])}, "
                      f"accepted matches only {pct(m['coverage_present_points']['accepted_only'])}",
                      f"- Grade agreement, exact / coarse: all cards {pct(m['grade_agreement']['matcher_all_cards']['exact'])}"
                      f" / {pct(m['grade_agreement']['matcher_all_cards']['coarse'])}; accepted only "
                      f"{pct(m['grade_agreement']['accepted_only']['exact'])} / {pct(m['grade_agreement']['accepted_only']['coarse'])}"
                      f" (n = {m['grade_agreement']['accepted_only']['n']})", "",
                      "| Group | Cards | Accepted | Declined | Unsure | Share accepted |", "|---|---|---|---|---|---|"]
            for key, label in (("by_tier", "Tier "), ("by_reason_code", "")):
                for g, v in m[key].items():
                    lines.append(f"| {label}{g} | {v['n_cards']} | {v['accepted']} | {v['declined']} | {v['unsure']} | "
                                 f"{fmt_share(v['share_accepted'])} |")
            lines.append("")
        u = s.get("missed")
        if u:
            lines += [f"**Missed deck** ({u['n_cards']} sampled of {u['n_unmatched_present']} unmatched present points): "
                      f"{u['decided']} decided, {u['accepted']} real matches, {u['declined']} not, {u['unsure']} unsure.", "",
                      f"- Sampled unmatched points that are real matches: {fmt_share(u['share_real_match'])}", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", help="exported JSON files")
    ap.add_argument("--review-dir", default=str(B.OUT))
    args = ap.parse_args()
    rd = Path(args.review_dir)
    key = json.loads((rd / "KEY.json").read_text())
    decks = {p.stem: read_deck(p) for p in sorted(rd.glob("set_*_*.html"))}
    got = merge_exports([Path(p) for p in args.exports], decks)

    summary = {"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "inputs": [str(p) for p in args.exports], "sets": {}}
    for letter, info in sorted(key["sets"].items()):
        s = {"run": info["run"]}
        for kind in ("matches", "missed"):
            did = f"set_{letter}_{kind}"
            if did not in decks:
                continue
            if decks[did]["deck_hash"] != info["files"][kind]["deck_hash"]:
                raise SystemExit(f"{did}.html does not match KEY.json; rebuild both together")
            g = got.get(did)
            res = (summarise_matches if kind == "matches" else summarise_missed)(decks[did], g)
            res["names"] = sorted(g["names"]) if g else []
            res["files"] = g["files"] if g else []
            s[kind] = res
        summary["sets"][letter] = s
    (rd / "summary.json").write_text(json.dumps(summary, indent=1))
    write_md(summary, rd / "SUMMARY.md")
    for letter, s in summary["sets"].items():
        m, u = s.get("matches", {}), s.get("missed", {})
        print(f"set {letter} ({s['run']}): matches {m.get('decided', 0)}/{m.get('n_cards', 0)} decided, "
              f"accepted {fmt_share(m['share_accepted']) if m else 'n/a'}; missed {u.get('decided', 0)}/{u.get('n_cards', 0)} decided")
    print(f"written {rd / 'summary.json'} and {rd / 'SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
