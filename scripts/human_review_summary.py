"""Summary of the author's review of the matcher (rule v2.3), with the author's coding.

Coding stated by the reviewer on 2026-11-15, used for all four decks:
  accept  = both sides describe the same clause and give the same judgment
  decline = both sides describe the same clause but the judgment differs
  unsure  = the two sides do not describe the same clause (not a match)
So a pair is a real match when the decision is accept or decline.
Nine cards of set_A_matches carry a note saying the pair is on a different topic while the
decision is accept or decline. The reviewer confirmed on 2026-11-15 that these are
mismatches, so they are counted as unsure (OVERRIDES below).

    python scripts/human_review_summary.py
Reads results/v4/human_review/exports/*.json and the four decks; writes
results/v4/human_review/summary_author_coding.json.
"""
import collections, glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import human_review_apply as A

RD = Path(__file__).resolve().parents[1] / "results/v4/human_review"
N_PRESENT = 697
OVERRIDES = {"set_A_matches": ["m097", "m128", "m150", "m182", "m247", "m248", "m249", "m250", "m261"]}


def sh(k, n):
    p, lo, hi = A.wilson(k, n)
    return {"k": k, "n": n, "share": p, "lo": lo, "hi": hi}


def main():
    key = json.loads((RD / "KEY.json").read_text())
    ex = {}
    for f in sorted(glob.glob(str(RD / "exports/*.json"))):
        e = json.loads(Path(f).read_text())
        ex[e["deck_id"]] = e
    out = {"coding": __doc__.split("\n\n")[1], "sets": {}}
    for s, meta in key["sets"].items():
        r = {"run": meta["run"]}
        for kind in ("matches", "missed"):
            deck = A.read_deck(RD / f"set_{s}_{kind}.html")
            e = ex[deck["deck_id"]]
            assert e["deck_hash"] == deck["deck_hash"] and len(e["cards"]) == len(deck["cards"])
            dec = {c["card_id"]: c["decision"] for c in e["cards"]}
            for cid in OVERRIDES.get(deck["deck_id"], []):
                assert dec[cid] in ("accept", "decline")
                dec[cid] = "unsure"
            c = collections.Counter(dec.values())
            real = c["accept"] + c["decline"]
            d = {"n_cards": len(deck["cards"]), "accept": c["accept"], "decline": c["decline"], "unsure": c["unsure"],
                 "n_overridden_to_unsure": len(OVERRIDES.get(deck["deck_id"], [])),
                 "real_match": sh(real, len(deck["cards"])),
                 "same_judgment_among_real": sh(c["accept"], real)}
            cards = [(k, dec[k["card_id"]]) for k in deck["cards"]]
            d["same_grade_label_among_real"] = sh(sum(k["point"]["grade"] == k["finding"]["grade"] for k, x in cards if x != "unsure"), real)
            if kind == "matches":
                d["by_tier"] = {}
                for t in (1, 2, 3):
                    ks = [x for k, x in cards if k["matcher"]["tier"] == t]
                    d["by_tier"][str(t)] = sh(sum(x != "unsure" for x in ks), len(ks))
            r[kind] = d
        m, u = r["matches"], r["missed"]
        n_cov = m["n_cards"]; n_un = N_PRESENT - n_cov
        r["coverage"] = {"matcher": n_cov / N_PRESENT,
                         "confirmed_matches_only": m["real_match"]["k"] / N_PRESENT,
                         "estimate_with_missed": (m["real_match"]["k"] + n_un * u["real_match"]["share"]) / N_PRESENT,
                         "n_unmatched_present": n_un,
                         "note": "estimate_with_missed scales the missed-sample share to all unmatched present points; "
                                 "the sample shows only the nearest finding per point, so it is a lower bound on misses"}
        out["sets"][s] = r
    (RD / "summary_author_coding.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["sets"], indent=1))


if __name__ == "__main__":
    main()
