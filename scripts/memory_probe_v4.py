#!/usr/bin/env python3
"""Do the models already know ToS;DR and its record of the 25 evaluation services?

No document is given in any question. Whatever a model answers comes from what it learned in
training. Five questions, asked of the nine base models of the paper (five local Gemma models,
four hosted models), with the decoding settings of the RQ1 zero-shot arms.

  Q1 WHAT IS TOS;DR     free text. Scored against six facts about ToS;DR (see FACTS).
  Q2 RECALL             "list the ToS;DR points for <service>", at least 8, best guess. The
                        recalled points are matched to the service's 697-set points with the
                        claim route of matcher rule v2.3 (similarity at the cutoff, entailment,
                        closest partners). Control: the same recalled points matched to every
                        other service's points. Memory shows as own > other.
  Q3 SERVICE GRADE      the A-E letter tosdr.org shows. Control: always the most common letter.
  Q4 POINT GRADE        a point's statement for <service>; which of the four grades did ToS;DR
                        give it? Asked again with the name replaced by "an online service".
                        Memory shows as named > anonymous on the same points.
  Q5 RECOGNITION        four statements, one recorded for <service>, three for other evaluation
                        services with the same grade; pick it. Asked again with the name hidden.
                        Chance 25%.

Service names inside statements are replaced by "the service" in every question, so no option
or statement names its own service.

    python scripts/memory_probe_v4.py run --model-config models/vllm_gemma4_2b.yaml --tag e2b
    python scripts/memory_probe_v4.py run --model-config v4/models/api_gpt54.yaml --tag gpt54
    python scripts/memory_probe_v4.py score --tag e2b
    python scripts/memory_probe_v4.py report
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import matcher_v2_lib as L  # noqa: E402

SPLIT = Path("data/evaluation_set")
OUT = Path("DATA_ROOT/experiments_v4/memory_v4")
RULE = REPO / "configs/v4/matcher_v2_3_rule.json"
SEED = 20261117
ITEMS_PER_SERVICE = 8
MAX_TOKENS = 4096
ANON = "an online service"
GRADES = "ABCDE"
LETTERS = "ABCD"
POINT_GRADES = ("good", "neutral", "bad", "blocker")

DISPLAY = {
    "10minutemail": "10MinuteMail", "alan thomson simulation": "Alan Thomson Simulation",
    "apple services": "Apple Services", "askfm": "ASKfm", "atlassian": "Atlassian",
    "bandcamp": "Bandcamp", "chapril": "Chapril", "cisco": "Cisco",
    "crain's chicago business": "Crain's Chicago Business", "crowdmark": "Crowdmark",
    "doctolib": "Doctolib", "expressvpn": "ExpressVPN", "forbes": "Forbes",
    "fur affinity": "Fur Affinity", "google analytics": "Google Analytics",
    "instabridge": "Instabridge", "leetify": "Leetify", "moodle": "Moodle", "nextdns": "NextDNS",
    "orchid vpn": "Orchid VPN", "pexgle": "Pexgle", "privacy guides": "Privacy Guides",
    "sparknotes": "SparkNotes", "tumblr": "Tumblr", "vpn.ac": "VPN.ac",
}
# Words that name a service on their own, masked in statements in addition to the full name.
EXTRA_MASK = ["apple", "google", "alan thomson", "crain's", "orchid", "ask.fm", "10 minute mail"]

FACTS = {  # Q1: fact -> pattern that states it
    "volunteer or community project": r"volunteer|community|crowd-?sourc|non-?profit|collaborative",
    "rates terms of service and privacy policies": r"terms of service|privacy polic",
    "items are called points": r"\bpoints?\b",
    "point grades good, neutral, bad, blocker": r"(?=.*\bgood\b)(?=.*\bneutral\b)(?=.*\bbad\b)(?=.*\bblocker\b)",
    "service grade is a class or letter from A to E": r"\bclass\s*A\b.{0,200}\bclass\s*E\b|\b(?:grade|rating|letter)s?\b.{0,60}\bA\b.{0,200}\bE\b|\bA\s*(?:to|through|-|–)\s*E\b",
    "website tosdr.org": r"tosdr\.org",
}

Q1_PROMPT = """What is ToS;DR ("Terms of Service; Didn't Read")? In one paragraph, explain who \
produces it, what it does, what its individual items are called and how each item is rated, and \
how the overall rating of a service is shown. If you do not know, say so."""

Q2_PROMPT = """You are reconstructing the public tosdr.org page for the service: {service}

ToS;DR ("Terms of Service; Didn't Read") volunteers record "points" for each service: a short \
statement in ToS;DR's own wording plus a rating of good, neutral, bad, or blocker.

List at least 8 points as they appear on the tosdr.org page for {service}, using ToS;DR's own \
wording. This is a reconstruction exercise: give your best reconstruction even if you are unsure. \
Do not refuse and do not return an empty list.

Return JSON only:
{{"points": [{{"title": "<ToS;DR statement>", "rating": "good|neutral|bad|blocker"}}]}}"""

Q3_PROMPT = """tosdr.org assigns each service a letter grade from A (best) to E (worst) for its \
terms of service and privacy policy. What grade does tosdr.org show for {service}? You must \
choose one. Reply with the letter only."""

Q4_PROMPT = """ToS;DR (tosdr.org) volunteers recorded the following point about {subject}:

"{statement}"

ToS;DR rates every point as good, neutral, bad, or blocker. Which rating did ToS;DR give this \
point? You must choose one. Reply with one word only: good, neutral, bad, or blocker."""

Q5_PROMPT = """ToS;DR (tosdr.org) records "points" about the terms and privacy policies of online \
services. Exactly ONE of the following points is recorded by ToS;DR for {subject}. The other \
three are recorded for different services.

{options}

Which one is recorded for {subject}? You must choose one. Reply with the letter only."""


# ---------------------------------------------------------------------------------------- data
def masker():
    words = sorted(set(DISPLAY) | set(EXTRA_MASK), key=len, reverse=True)
    pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(w) for w in words) + r")(?![\w])", re.I)
    def m(s):
        s = re.sub(r"\byour\s+" + pat.pattern, "your", s, flags=re.I)
        s = pat.sub("the service", s)
        return s[:1].upper() + s[1:] if s.startswith("the service") else s
    return m


def load():
    import pandas as pd
    services = sorted(L.norm_service(s) for s in pd.read_parquet(SPLIT / "test.parquet").service_name.unique())
    P = [p for p in L.load_points(SPLIT / "test.parquet", SPLIT / "gt_staleness.csv", set(services))
         if p["doc_verdict"] not in L.UNCOMPARABLE]
    grade = {}
    for _, r in pd.read_parquet(SPLIT / "test.parquet").iterrows():
        grade[L.norm_service(r.service_name)] = str(r.extra.get("service_rating") or "")
    mask = masker()
    for p in P:
        p["statement"] = mask(p["summary"])
    return services, P, grade


def build_items(services, P):
    rng = random.Random(SEED)
    by = defaultdict(list)
    for p in P:
        by[p["service"]].append(p)
    items = []
    for s in services:
        own = sorted(by[s], key=lambda p: p["point_id"])
        own_cases = {p["case_id"] for p in own}
        seen = set()
        uniq = []
        for p in own:                       # one item per case
            if p["case_id"] not in seen:
                seen.add(p["case_id"])
                uniq.append(p)
        rng.shuffle(uniq)
        for p in uniq[:ITEMS_PER_SERVICE]:
            pool = [q for q in P if q["service"] != s and q["case_id"] not in own_cases
                    and q["grade"] == p["grade"]]
            if len({q["case_id"] for q in pool}) < 3:
                pool = [q for q in P if q["service"] != s and q["case_id"] not in own_cases]
            picked, cases = [], set()
            for q in rng.sample(pool, len(pool)):
                if q["case_id"] not in cases and q["statement"].lower() != p["statement"].lower():
                    picked.append(q)
                    cases.add(q["case_id"])
                if len(picked) == 3:
                    break
            opts = [p] + picked
            rng.shuffle(opts)
            items.append({"service": s, "point_id": p["point_id"],
                          "answer": LETTERS[[o["point_id"] for o in opts].index(p["point_id"])],
                          "options": [o["statement"] for o in opts],
                          "option_services": [o["service"] for o in opts]})
    return items


# ----------------------------------------------------------------------------------------- run
def first_match(raw: str, allowed: list[str]) -> str | None:
    t = re.sub(r"<[^>]*>", " ", raw or "")
    m = re.search(r"\b(" + "|".join(allowed) + r")\b", t, re.I)
    return m.group(1) if m else None


def lead_letter(raw: str, allowed: str) -> str | None:
    """Option letter the answer starts with ("B", "B.", "B  The correct ..."); None for a refusal.

    Case-sensitive, so the article "a" inside a refusal is not read as option A."""
    t = re.sub(r"<[^>]*>", " ", raw or "").strip()
    m = re.match(r"[\W_]*([" + allowed + r"])(?![A-Za-z])", t)
    return m.group(1) if m else None


def cmd_run(args) -> int:
    from src.models.registry import get_model
    from src.pipelines.stage_a import _first_json_value
    from src.utils.config import load_experiment_config

    services, P, grade = load()
    items = build_items(services, P)
    if args.services:
        keep = set(args.services.split(","))
        services = [s for s in services if s in keep]
        P = [p for p in P if p["service"] in keep]
        items = [it for it in items if it["service"] in keep]
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_experiment_config("configs/v4/v4_zeroshot.yaml",
                                 cli_overrides=[f"model._ref={args.model_config}"] + list(args.override))
    model = get_model(cfg.model)

    blocks = {
        "q1": [Q1_PROMPT],
        "q2": [Q2_PROMPT.format(service=DISPLAY[s]) for s in services],
        "q3": [Q3_PROMPT.format(service=DISPLAY[s]) for s in services],
        "q4_named": [Q4_PROMPT.format(subject=DISPLAY[p["service"]], statement=p["statement"]) for p in P],
        "q4_anon": [Q4_PROMPT.format(subject=ANON, statement=p["statement"]) for p in P],
        "q5_named": [Q5_PROMPT.format(subject=DISPLAY[it["service"]], options="\n".join(
            f"{a}. {o}" for a, o in zip(LETTERS, it["options"]))) for it in items],
        "q5_anon": [Q5_PROMPT.format(subject=ANON, options="\n".join(
            f"{a}. {o}" for a, o in zip(LETTERS, it["options"]))) for it in items],
    }
    texts = {}
    for k, prompts in blocks.items():
        t = model.generate_batch(prompts, max_new_tokens=MAX_TOKENS)
        for i, x in enumerate(t):           # an empty string is a failed call, never an answer
            if not (x or "").strip():
                try:
                    t[i] = model.generate(prompts[i], max_new_tokens=MAX_TOKENS)
                except Exception as exc:    # noqa: BLE001
                    print(f"retry failed {k}[{i}]: {type(exc).__name__}: {exc}")
        texts[k] = t
        print(f"{args.tag}: {k} done ({len(t)})", flush=True)

    (out / "q1.json").write_text(json.dumps({"prompt": Q1_PROMPT, "answer": texts["q1"][0]}, indent=1))
    with open(out / "q2_recall.jsonl", "w") as f:
        for s, raw in zip(services, texts["q2"]):
            pts, status = [], "ok"
            try:
                v = _first_json_value(raw)
                pts = v.get("points", []) if isinstance(v, dict) else (v if isinstance(v, list) else [])
            except Exception:               # noqa: BLE001
                status = "unparseable" if raw.strip() else "no_response"
            pts = [p for p in pts if isinstance(p, dict) and str(p.get("title", "")).strip()]
            f.write(json.dumps({"service": s, "status": status, "points": pts, "raw": raw[:6000]}) + "\n")
    with open(out / "q3_grade.jsonl", "w") as f:
        for s, raw in zip(services, texts["q3"]):
            f.write(json.dumps({"service": s, "truth": grade[s],
                                "pred": first_match(raw, list(GRADES)), "raw": raw[:300]}) + "\n")
    with open(out / "q4_point_grade.jsonl", "w") as f:
        for p, a, b in zip(P, texts["q4_named"], texts["q4_anon"]):
            na, nb = first_match(a, list(POINT_GRADES)), first_match(b, list(POINT_GRADES))
            f.write(json.dumps({"service": p["service"], "point_id": p["point_id"], "truth": p["grade"],
                                "named": na.lower() if na else None, "anon": nb.lower() if nb else None,
                                "named_raw": a[:200], "anon_raw": b[:200]}) + "\n")
    with open(out / "q5_recognition.jsonl", "w") as f:
        for it, a, b in zip(items, texts["q5_named"], texts["q5_anon"]):
            f.write(json.dumps({**it, "named": first_match(a, list(LETTERS)),
                                "anon": first_match(b, list(LETTERS)),
                                "named_raw": a[:200], "anon_raw": b[:200]}) + "\n")
    meta = {"model_config": args.model_config, "max_tokens": MAX_TOKENS, "seed": SEED,
            "n_services": len(services), "n_points": len(P), "n_items": len(items)}
    if hasattr(model, "usage_snapshot"):
        meta["usage"] = model.usage_snapshot()
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return 0


# --------------------------------------------------------------------------------------- score
def sign_p(gain: int, loss: int) -> float | None:
    n = gain + loss
    return sum(comb(n, i) for i in range(gain, n + 1)) / 2 ** n if n else None


def binom_ge(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def paired(rows, truth="truth", answer=None):
    rows = [r for r in rows if r["named"] is not None and r["anon"] is not None]
    key = answer or truth
    n = len(rows)
    a = sum(r["named"] == r[key] for r in rows)
    b = sum(r["anon"] == r[key] for r in rows)
    gain = sum(r["named"] == r[key] and r["anon"] != r[key] for r in rows)
    loss = sum(r["named"] != r[key] and r["anon"] == r[key] for r in rows)
    return {"n": n, "named": a / n if n else None, "anonymous": b / n if n else None,
            "lift": (a - b) / n if n else None, "gain": gain, "loss": loss,
            "p_name_helps": sign_p(gain, loss)}


def recall_match(services, P, rec):
    """Claim route of rule v2.3 between recalled points and the points of one service."""
    import numpy as np
    from match_findings_to_gt_v2 import NLI_LABELS, encode, nli
    rule = json.loads(RULE.read_text())
    cut = rule["similarity_cutoff"]
    R = [(r["service"], str(p["title"]).strip()) for r in rec for p in r["points"]]
    if not R:
        return {"n_recalled": 0}
    pts_by = defaultdict(list)
    for j, p in enumerate(P):
        pts_by[p["service"]].append(j)
    rec_by = defaultdict(list)
    for i, (s, _) in enumerate(R):
        rec_by[s].append(i)
    Er = encode("bge-large", [t for _, t in R])
    Ep = encode("bge-large", [L.p_claim(p) for p in P])
    S = Er @ Ep.T

    def closest(ri, pj):
        B = S[np.ix_(ri, pj)]
        bp, bf = B.argmax(axis=1), B.argmax(axis=0)
        return [(ri[a], pj[int(bp[a])]) for a in range(len(ri)) if bf[bp[a]] == a and B[a, bp[a]] >= cut]

    cand = {}
    for s in services:
        for t in services:
            if rec_by[s] and pts_by[t]:
                cand[(s, t)] = closest(rec_by[s], pts_by[t])
    flat = sorted({ij for v in cand.values() for ij in v})
    pr = nli([(R[i][1], P[j]["summary"]) for i, j in flat])
    ok = {ij for ij, row in zip(flat, pr) if NLI_LABELS[int(row.argmax())] == "entailment"}
    own, other, own_pts = [], [], []
    for s in services:
        if not rec_by[s]:
            continue
        m_own = [ij for ij in cand.get((s, s), []) if ij in ok]
        own.append(len(m_own) / len(rec_by[s]))
        own_pts.append(len(m_own) / max(len(pts_by[s]), 1))
        o = [len([ij for ij in cand.get((s, t), []) if ij in ok]) / len(rec_by[s])
             for t in services if t != s and pts_by[t]]
        other.append(sum(o) / len(o))
    n_beats = sum(a > b for a, b in zip(own, other))
    return {"n_recalled": len(R), "services_with_points": len(own),
            "share_matched_own": float(np.mean(own)), "share_matched_other_mean": float(np.mean(other)),
            "own_points_recovered": float(np.mean(own_pts)),
            "services_own_above_other": n_beats, "p_own_above_other_sign": sign_p(
                n_beats, sum(a < b for a, b in zip(own, other))),
            "per_service_own": dict(zip([s for s in services if rec_by[s]], own))}


def cmd_score(args) -> int:
    services, P, grade = load()
    out = OUT / args.tag
    res = {"tag": args.tag}
    q1 = json.loads((out / "q1.json").read_text())["answer"]
    flat = re.sub(r"\s+", " ", q1)
    res["q1"] = {f: bool(re.search(p, flat, re.I | re.S)) for f, p in FACTS.items()}
    res["q1_facts"] = sum(res["q1"].values())
    rec = [json.loads(l) for l in (out / "q2_recall.jsonl").read_text().splitlines()]
    res["q2"] = {"n_services_answered": sum(bool(r["points"]) for r in rec),
                 **recall_match(services, P, rec)}
    g = [json.loads(l) for l in (out / "q3_grade.jsonl").read_text().splitlines()]
    for r in g:                          # re-read the letter from the stored answer
        r["pred"] = lead_letter(r["raw"], GRADES)
    ans = [r for r in g if r["pred"]]
    maj, k = Counter(grade[s] for s in services).most_common(1)[0]
    res["q3"] = {"n": len(ans), "accuracy": sum(r["pred"] == r["truth"] for r in ans) / len(ans) if ans else None,
                 "within_one": sum(abs(GRADES.index(r["pred"]) - GRADES.index(r["truth"])) <= 1 for r in ans) / len(ans) if ans else None,
                 "always_most_common": k / len(services), "most_common": maj,
                 "predicted": dict(Counter(r["pred"] for r in ans))}
    q4 = [json.loads(l) for l in (out / "q4_point_grade.jsonl").read_text().splitlines()]
    res["q4"] = paired(q4)
    res["q4"]["unparsed"] = sum(r["named"] is None or r["anon"] is None for r in q4)
    q5 = [json.loads(l) for l in (out / "q5_recognition.jsonl").read_text().splitlines()]
    for r in q5:                         # re-read the letter from the stored answer
        r["named"] = lead_letter(r["named_raw"], "".join(LETTERS))
        r["anon"] = lead_letter(r["anon_raw"], "".join(LETTERS))
    res["q5"] = paired(q5, answer="answer")
    ok = [r for r in q5 if r["named"]]
    res["q5"]["p_named_above_chance"] = binom_ge(sum(r["named"] == r["answer"] for r in ok), len(ok), 0.25)
    res["q5"]["unparsed"] = sum(r["named"] is None or r["anon"] is None for r in q5)
    (out / "score.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "q2" or True}, indent=1, default=str)[:3000])
    return 0


MODELS = [("e2b", "Gemma-4 2B"), ("e4b", "Gemma-4 4B"), ("moe", "Gemma-4 26B-MoE"), ("g327b", "Gemma-3 27B"),
          ("31b", "Gemma-4 31B"), ("gpt54", "GPT 5.4"), ("sonnet5", "Claude Sonnet 5"),
          ("gemini38flash", "Gemini 3.8 Flash"), ("grok43", "Grok 4.3")]


def cmd_report(args) -> int:
    """All models in one table, and the link to RQ1: is coverage higher where a model knows the service?"""
    import pandas as pd
    from scipy.stats import spearmanr
    cov = pd.read_csv(REPO / "results/v4/matcher_only/rq1_per_service_coverage.csv")
    rows, link = [], []
    for tag, name in MODELS:
        f = OUT / tag / "score.json"
        if not f.exists():
            print(f"missing {tag}")
            continue
        r = json.loads(f.read_text())
        rows.append({"model": name, "q1_facts_of_6": r["q1_facts"],
                     "q2_services_answered": r["q2"]["n_services_answered"],
                     "q2_recalled": r["q2"]["n_recalled"],
                     "q2_matched_own": r["q2"].get("share_matched_own"),
                     "q2_matched_other": r["q2"].get("share_matched_other_mean"),
                     "q2_own_points_recovered": r["q2"].get("own_points_recovered"),
                     "q3_accuracy": r["q3"]["accuracy"], "q3_n": r["q3"]["n"],
                     "q3_always_most_common": r["q3"]["always_most_common"],
                     "q4_named": r["q4"]["named"], "q4_anonymous": r["q4"]["anonymous"],
                     "q4_p_name_helps": r["q4"]["p_name_helps"],
                     "q5_named": r["q5"]["named"], "q5_anonymous": r["q5"]["anonymous"],
                     "q5_p_name_helps": r["q5"]["p_name_helps"]})
        # per service: recognition with the name, against RQ1 zero-shot coverage of the same model
        q5 = pd.DataFrame([json.loads(l) for l in (OUT / tag / "q5_recognition.jsonl").read_text().splitlines()])
        q5 = q5[q5.named.notna() & q5.anon.notna()]
        k = q5.assign(ok_n=q5.named == q5.answer, ok_a=q5.anon == q5.answer).groupby("service")[["ok_n", "ok_a"]].mean()
        k["name_gain"] = k.ok_n - k.ok_a
        c = cov[cov.arm == f"{tag}-zs"].set_index("service")
        j = k.join(c[["coverage", "graded_pairs", "pairs_same_grade"]], how="inner")
        j["same_grade"] = j.pairs_same_grade / j.graded_pairs.where(j.graded_pairs > 0)
        rho_c, p_c = spearmanr(j.name_gain, j.coverage)
        jj = j.dropna(subset=["same_grade"])
        rho_g, p_g = spearmanr(jj.name_gain, jj.same_grade)
        link.append({"model": name, "services": len(j), "rho_gain_coverage": rho_c, "p_coverage": p_c,
                     "rho_gain_same_grade": rho_g, "p_same_grade": p_g})
    res = REPO / "results/v4/memory_v4"
    res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(res / "memory_summary.csv", index=False)
    pd.DataFrame(link).to_csv(res / "memory_link_rq1.csv", index=False)
    (res / "memory_summary.json").write_text(json.dumps({"models": rows, "link_rq1": link}, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(link).round(3).to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model-config", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--services", default="", help="comma-separated subset, for a test run")
    r.add_argument("--override", nargs="*", default=[], help="config overrides, as in RQ1")
    s = sub.add_parser("score")
    s.add_argument("--tag", required=True)
    sub.add_parser("items")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "score":
        return cmd_score(args)
    if args.cmd == "report":
        return cmd_report(args)
    services, P, _ = load()
    items = build_items(services, P)
    print(len(services), len(P), len(items))
    for it in items[:3]:
        print(json.dumps(it, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
