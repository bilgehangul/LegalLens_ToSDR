#!/usr/bin/env python3
"""Draw the 6 services that bring the v4 evaluation set to 25 (19 kept from v3 + 6 new).

    python scripts/make_v4_split.py --order-only            # print the fixed draw order
    python scripts/make_v4_split.py --review REVIEW.json    # walk the order and screen
    python scripts/make_v4_split.py --review REVIEW.json --write

Pool. The 41 services of the 61-service seed-42 test pool (the services in the v2 chunk
manifest, the same pool `make_v3_split.py` drew from) that v3 did not draw. They are seed-42
test services, so they are not in train.parquet / train_augmented.parquet and they are in the
RAG KB exclusion list (`kb_data/indices/combined_v2/config.yaml`); `--order-only` re-checks
both claims and stops if either fails.

Order (fixed before any screening, depends only on chunk counts, names and the seed). The 61
services are cut into the same four chunk-count strata as v3 (sorted by (chunks, name), cut at
i*61//4). Each stratum's candidates, sorted by (chunks, name), are shuffled with one
random.Random(seed) in stratum order 1..4, and the strata are then taken round-robin
(1,2,3,4,1,2,3,4,...) so the accepted set spreads across sizes.

Screen (pre-stated; looks only at documents and ToS;DR points, never at model output). Walk the
order and accept a service only if all of these hold, until 6 are accepted:
  a. at least one usable scraped .txt (pipeline resolver `find_scraped_dir` on the v3 source
     tree, and `corpus_health.check_text`)
  b. every usable document is under 30,000 cl100k_base tokens (stripped text, the chunker's
     counter); one document over rejects the service (no trimming)
  c. the files are the legal documents (not sign-up / cookie / error / login / navigation
     pages). This is a HAND reading of head, middle and tail of each file, recorded in the
     REVIEW json; the script only computes helpers (exact and near duplicates). A service that
     passes a, b, d, e and has no review entry stops the walk so it can be read.
  d. not the same company as one of the 19 kept v3 services (ToS;DR `urls` domains compared,
     plus the hand list SAME_COMPANY below)
  e. at least 10 ToS;DR points, and at least half of the points that carry a quote are
     PRESENT by `scripts/check_gt_staleness.py` (unmodified, default thresholds), run on the
     v3 source tree with a one-service split
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports
import pandas as pd
import tiktoken
import yaml

from src.pipelines.base import build_scraped_index, find_scraped_dir
from src.utils.corpus_health import check_text

REPO = Path(__file__).resolve().parent.parent
MANIFEST = Path("DATA_ROOT/experiments/zero_shot/"
                "v2_g327b-zs_ws/chunk_manifest.jsonl")
SOURCE_SPLIT_DIR = Path("HOME/legal_lens/data/processed/splits/seed_42")
V3_SERVICES = REPO / "data/processed/splits/v3_20/services.json"
SRC_SCRAPED = Path("HOME/legal_lens/data/scraped")
RAW = Path("HOME/legal_lens/data/raw/tosdr_services")
EVIDENCE = Path("data/evaluation_set/tosdr_point_evidence.jsonl")
KB_CONFIG = Path("DATA_ROOT/kb_data/indices/combined_v2/config.yaml")
OUT_DIR = Path("data/evaluation_set")
EXCLUDED_FOR_GOOD = {"roblox": "v3 scraped file was the sign-up page; no legal document "
                               "(configs/v3/excluded_services.json, data_v4/ROBLOX_TODO.md)"}
N_NEW = 6
MAX_TOKENS = 30_000
MIN_POINTS = 10
MIN_PRESENT_SHARE = 0.5
# Hand list of candidate -> kept-v3 service known to be the same company. Checked by reading
# the ToS;DR names and `urls` of all 41 candidates (none found; e.g. "translate" is
# translate.com, not Google).
SAME_COMPANY: dict[str, str] = {}

ENC = tiktoken.get_encoding("cl100k_base")


def chunks_per_service() -> dict[str, int]:
    n: collections.Counter = collections.Counter()
    for line in MANIFEST.read_text(errors="replace").splitlines():
        if line.strip():
            n[json.loads(line)["service_name"]] += 1
    return dict(n)


def draw_order(counts: dict[str, int], v3: list[str], seed: int) -> list[dict]:
    ordered = sorted(counts, key=lambda s: (counts[s], s))
    k = 4
    strata = [ordered[i * len(ordered) // k:(i + 1) * len(ordered) // k] for i in range(k)]
    rng = random.Random(seed)
    per = []
    for i, s in enumerate(strata):
        c = sorted((x for x in s if x not in v3), key=lambda x: (counts[x], x))
        rng.shuffle(c)
        per.append(c)
    order = []
    for j in range(max(len(p) for p in per)):
        for i, p in enumerate(per):
            if j < len(p):
                order.append({"rank": len(order) + 1, "service": p[j], "stratum": i + 1,
                              "stratum_chunk_range": [counts[strata[i][0]], counts[strata[i][-1]]],
                              "v2_chunks": counts[p[j]]})
    return order


def norm(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def raw_records() -> dict[str, dict]:
    out = {}
    for f in sorted(RAW.glob("*.json")):
        d = json.loads(f.read_text())
        out.setdefault(norm(d["name"]), {**d, "_file": str(f)})
    return out


def domains(rec: dict) -> set[str]:
    out = set()
    for u in rec.get("urls") or []:
        h = re.sub(r"^https?://", "", u).split("/")[0].lower()
        parts = h.split(".")
        out.add(".".join(parts[-2:]) if len(parts) >= 2 else h)
    return out


def ngrams(t: str, n: int = 8) -> set:
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def screen_docs(service: str, index: dict) -> dict:
    d = find_scraped_dir(service, SRC_SCRAPED, index)
    res = {"dir": d.name if d else None, "files": [], "unusable": [], "dups": []}
    if d is None:
        return res
    texts = {}
    for p in sorted(d.glob("*.txt")):
        b = p.read_bytes()
        t = b.decode("utf-8", errors="replace").strip()
        v = check_text(t) if t else None
        if not t or not v.ok:
            res["unusable"].append({"file": p.name, "reason": "empty" if not t else
                                    f"{v.reason}: {v.detail}"})
            continue
        texts[p.name] = t
        res["files"].append({"file": p.name, "bytes": len(b), "chars": len(t),
                             "tokens_cl100k": len(ENC.encode(t, disallowed_special=())),
                             "sha256": hashlib.sha256(b).hexdigest()})
    names = sorted(texts)
    grams = {n: ngrams(texts[n]) for n in names}
    sha = {f["file"]: f["sha256"] for f in res["files"]}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga, gb = grams[a], grams[b]
            if not ga or not gb:
                continue
            inter = len(ga & gb)
            jac = inter / len(ga | gb)
            cont = inter / min(len(ga), len(gb))
            if sha[a] == sha[b] or jac >= 0.5 or cont >= 0.8:
                res["dups"].append({"a": a, "b": b, "exact": sha[a] == sha[b],
                                    "jaccard8": round(jac, 3), "containment8": round(cont, 3)})
    return res


def staleness(service: str, rows: pd.DataFrame, workdir: Path, reuse: bool) -> pd.DataFrame:
    workdir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", service).strip("_")
    sp, out = workdir / f"split_{slug}.parquet", workdir / f"staleness_{slug}.csv"
    if reuse and out.exists() and sp.exists() and pd.read_parquet(sp).equals(
            rows.reset_index(drop=True)):
        return pd.read_csv(out)   # same one-service split already checked
    rows.to_parquet(sp, index=False)
    r = subprocess.run([sys.executable, str(REPO / "scripts/check_gt_staleness.py"),
                        "--split", str(sp), "--scraped", str(SRC_SCRAPED), "-o", str(out)],
                       cwd=REPO, capture_output=True, text=True)
    (workdir / f"staleness_{slug}.stdout.txt").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"check_gt_staleness failed for {service}:\n{r.stderr}")
    return pd.read_csv(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--order-only", action="store_true")
    ap.add_argument("--review", default=None, help="hand-review json for criterion c")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--reuse-staleness", action="store_true",
                    help="reuse screen/staleness_<svc>.csv when its one-service split is unchanged")
    args = ap.parse_args()
    out = Path(args.out)

    counts = chunks_per_service()
    v3 = json.loads(V3_SERVICES.read_text())["services"]
    assert set(v3) <= set(counts), "v3 services not all in the pool"
    kept = [s for s in v3 if s not in EXCLUDED_FOR_GOOD]
    cands = sorted(set(counts) - set(v3))

    # pool claims: not in FT training, in the KB exclusion list
    train = set()
    for f in ("train.parquet", "train_augmented.parquet"):
        train |= {norm(x) for x in pd.read_parquet(SOURCE_SPLIT_DIR / f,
                                                   columns=["service_name"]).service_name}
    kb_ex = {norm(x) for x in yaml.safe_load(KB_CONFIG.read_text())["exclusion_list"]}
    test = pd.read_parquet(SOURCE_SPLIT_DIR / "test.parquet")
    test_svcs = {norm(x) for x in test.service_name}
    bad = [c for c in cands if norm(c) in train or norm(c) not in kb_ex or norm(c) not in test_svcs]
    if bad:
        raise SystemExit(f"pool claim fails for {bad}")

    order = draw_order(counts, v3, args.seed)
    print(f"pool {len(counts)} services; v3 drew {len(v3)}; candidates {len(cands)}; seed {args.seed}")
    for o in order:
        print(f"  {o['rank']:2d}  stratum {o['stratum']} {o['stratum_chunk_range']}  "
              f"{o['v2_chunks']:4d}  {o['service']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "draw_order.json").write_text(json.dumps(
        {"seed": args.seed, "pool_size": len(counts), "n_candidates": len(cands),
         "order": order}, indent=2))
    if args.order_only:
        return 0

    review = json.loads(Path(args.review).read_text()) if args.review else {}
    raw = raw_records()
    kept_domains = {s: domains(raw[norm(s)]) for s in kept}
    index = build_scraped_index(SRC_SCRAPED)
    ev = {}
    for line in EVIDENCE.read_text(errors="replace").splitlines():
        if line.strip():
            r = json.loads(line)
            ev[r["point_id"]] = r

    log, accepted = [], []
    for o in order:
        if len(accepted) == N_NEW:
            break
        s = o["service"]
        rec = {**o, "reasons": []}
        docs = screen_docs(s, index)
        rec["docs"] = docs
        # a
        if not docs["files"]:
            rec["reasons"].append("a: no usable scraped .txt")
        # b
        over = [f for f in docs["files"] if f["tokens_cl100k"] >= MAX_TOKENS]
        if over:
            rec["reasons"].append("b: document(s) >= 30,000 cl100k tokens: " + ", ".join(
                f"{f['file']} ({f['tokens_cl100k']:,})" for f in over))
        # d
        dom = domains(raw[norm(s)])
        clash = [k for k, v in kept_domains.items() if v & dom]
        if s in SAME_COMPANY:
            clash.append(SAME_COMPANY[s])
        if clash:
            rec["reasons"].append(f"d: same company as {clash}")
        # e
        rows = test[test.service_name.map(norm) == norm(s)]
        rec["points"] = len(rows)
        if len(rows) < MIN_POINTS:
            rec["reasons"].append(f"e: {len(rows)} ToS;DR points (< {MIN_POINTS})")
        if docs["files"] and len(rows):
            st = staleness(s, rows, out / "screen", args.reuse_staleness)
            vc = st.verdict.value_counts().to_dict()
            rec["staleness"] = {k: int(v) for k, v in vc.items()}
            quoted = int(st.verdict.isin(["PRESENT", "PARTIAL", "ABSENT", "NO DOCS"]).sum())
            present = int((st.verdict == "PRESENT").sum())
            rec["points_with_quote"] = quoted
            rec["present_share"] = round(present / quoted, 3) if quoted else None
            if not quoted or present / quoted < MIN_PRESENT_SHARE:
                rec["reasons"].append(f"e: {present} of {quoted} quoted points PRESENT (< half)")
        # c (hand)
        if not rec["reasons"]:
            rv = review.get(s)
            if rv is None:
                rec["decision"] = "NEEDS HAND REVIEW (c)"
                log.append(rec)
                print(f"\nSTOP: {s!r} passes a, b, d, e; read its files and add a review entry:")
                for f in docs["files"]:
                    print(f"   {SRC_SCRAPED / docs['dir'] / f['file']}  {f['tokens_cl100k']:,} tok")
                for dpair in docs["dups"]:
                    print(f"   dup? {dpair}")
                break
            rec["review"] = rv
            if rv["verdict"] != "pass":
                rec["reasons"].append(f"c: {rv['reason']}")
        rec["decision"] = "accept" if not rec["reasons"] else "reject"
        if rec["decision"] == "accept":
            accepted.append(s)
        log.append(rec)

    print("\nwalk:")
    for r in log:
        print(f"  {r['rank']:2d} {r['service']:28} {r['decision']:8} "
              f"pts={r.get('points')} q={r.get('points_with_quote')} "
              f"present={r.get('present_share')}  {'; '.join(r['reasons'])}")
    (out / "draw_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    if len(accepted) < N_NEW:
        print(f"\naccepted {len(accepted)} of {N_NEW}; not writing split files")
        return 1
    print(f"\naccepted: {accepted}")
    if not args.write:
        return 0

    services = sorted(kept + accepted)
    keep = test[test.service_name.map(norm).isin({norm(x) for x in services})]
    keep.to_parquet(out / "test.parquet", index=False)
    (out / "services.json").write_text(json.dumps({
        "seed": args.seed, "n": len(services), "services": services,
        "kept_from_v3": kept, "new_in_v4": sorted(accepted),
        "excluded": [{"service": k, "reason": v} for k, v in EXCLUDED_FOR_GOOD.items()],
        "source_split": str(SOURCE_SPLIT_DIR / "test.parquet"),
        "pool": {"manifest": str(MANIFEST), "size": len(counts), "candidates": len(cands)},
        "screen": {"max_tokens_cl100k": MAX_TOKENS, "min_points": MIN_POINTS,
                   "min_present_share_of_quoted": MIN_PRESENT_SHARE,
                   "staleness_script": "scripts/check_gt_staleness.py (default thresholds)",
                   "hand_review": args.review},
        "draw_log": [{k: r.get(k) for k in ("rank", "service", "stratum", "v2_chunks", "decision",
                                            "reasons", "points", "points_with_quote",
                                            "present_share", "staleness")} for r in log],
        "ground_truth_rows": len(keep),
    }, indent=2, ensure_ascii=False))
    print(f"written {out}/services.json, test.parquet ({len(keep)} rows, {len(services)} services)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
