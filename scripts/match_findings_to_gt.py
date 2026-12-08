#!/usr/bin/env python3
"""Match generated findings to ToS;DR ground truth, and score what the match implies.

    python scripts/match_findings_to_gt.py --run-dir <run> [--out <dir>]
    python scripts/match_findings_to_gt.py --run-dir <run> --embedder legal-bert

## What can and cannot be matched

**ToS;DR DOES carry evidence quotes.** An earlier version of this file asserted the opposite
and the whole design was built on it. The quotes live in a separate file --
`data/reference/tosdr_point_evidence.jsonl`, field `evidence_text`, 93.8% populated, joined
on `point_id` -- not in the split itself, which is why looking only at the split's columns
gave the wrong answer.

FOUR ToS;DR strings are in play and they are NOT interchangeable. This list previously said
`text` was "the point title, ToS;DR's one-line SUMMARY. A paraphrase." That is wrong, and the
error propagated into a review workbook that printed the point and the quote as the same
string:

    text              the sentence quoted FROM the policy -- byte-identical to
                      `evidence_text` for 54.6% of points. NOT a summary.
    extra.summary     ToS;DR's own one-line summary, 93.9% populated (`labels` covers the
                      remaining 37 points)
    case_description  a per-case template, shared across every point in that case
    evidence_text     the volunteer's copied sentence, joined on point_id

Claim matching composes ToS;DR's side from `--gt-claim-fields`, default `text` +
`case_description`. Adding `summary` is the intuitive fix and it measured slightly WORSE on
the spine arm, so the composition is a flag with an A/B behind it rather than a decision.
Clause alignment and quote recovery use `evidence_text`, the only field that is policy
language on both sides. Judgments share a label space exactly -- ToS;DR `polarity` is
bad / good / neutral / blocker, the same four our prompt asks for -- so once claims are
paired, judgment agreement needs no mapping in between.

## The threshold is calibrated, not chosen

The failure mode of a semantic matcher is that everything looks a bit like everything, the
threshold gets tuned until the numbers look reasonable, and the result reports the tuning.
So the threshold here comes from an empirical null: findings from service A scored against
ground truth from service B are non-matches *by construction*, and their similarity
distribution says what a coincidence looks like on this data. The operating threshold is
the null's upper percentile, i.e. the point where a match would be a 1-in-100 accident.

If the real (same-service) distribution does not separate from that null, the matcher does
not work on this data and the script says so rather than reporting a rate.

## What the output means, and what it does not

A match says a generated finding and a ToS;DR point are talking about the same practice.
It does NOT say the finding is correct -- ToS;DR is a volunteer-curated, incomplete record
of a policy that may have changed since. So:

  matched          the model found something ToS;DR also recorded
  generated-only   the model found something ToS;DR did not record. Could be a real clause
                   ToS;DR missed, a policy change, or a bad finding. NOT scored as wrong.
  gt-only          ToS;DR recorded something the model did not surface. Could be a genuine
                   miss, or a point about a document we never scraped.

The user's review remains the arbiter of correctness. This is a cross-check that says where
to look, and it is deliberately reported as three buckets rather than a precision figure.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports
import numpy as np
import pandas as pd

LABELS = ("bad", "good", "neutral", "blocker")
# Words too common in policy prose to carry topical signal; leaving them in makes every
# legal sentence look like every other one.
_STOP = set("the a an of to and or in for with that this any such be is are as on by you "
            "your we our it its from may will not".split())
GT_SPLIT = Path("data/processed/splits/v3_20/test.parquet")
EVIDENCE = Path("data/evaluation_set/tosdr_point_evidence.jsonl")
STALENESS = Path("data/processed/splits/v3_20/gt_staleness.csv")
EXCLUDED_SERVICES = Path("configs/v3/excluded_services.json")
# Verdicts meaning "the model could not have found this", for either reason.
UNCOMPARABLE = ("ABSENT", "NO LEGAL DOC")
EMBEDDERS = {
    "minilm": "SCRATCH/models/minilm-l6-v2",
    "legal-bert": "nlpaueb/legal-bert-base-uncased",
}


def norm_service(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def _content_words(s: object) -> set[str]:
    import re
    return {w for w in re.findall(r"[a-z]{3,}", str(s or "").lower()) if w not in _STOP}


def clause_overlap(quote: object, gt_text: object) -> float:
    """How much of the shorter of (our evidence quote, ToS;DR's sentence) they share.

    The matcher pairs on CLAIM text, so a pair means "same practice", not "same sentence".
    Those are different things and conflating them is what makes a judgment comparison
    meaningless: ToS;DR's termination point may describe the repeat-infringer clause while
    our finding quotes the broad at-will clause two paragraphs down. Both readings are
    correct about their own sentence, and scoring them as a disagreement measures nothing.

    Containment rather than Jaccard because the two sides are very different lengths -- a
    12-word finding quote inside a 90-word ToS;DR case description should count as aligned.
    """
    a, b = _content_words(quote), _content_words(gt_text)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def load_gt(split: Path, services: set[str], evidence: Path, staleness: Path,
            claim_fields: tuple[str, ...] = ("text", "case_description")) -> list[dict]:
    """ToS;DR points, each carrying its cited policy sentence and whether that sentence
    still exists in the document we actually gave the model.

    FOUR ToS;DR strings are in play and they are NOT interchangeable. An earlier version of
    this docstring said `text` was "the point title -- ToS;DR's one-line SUMMARY", and that
    belief is what produced a workbook printing the point and the quote as the same string:

      text              the sentence quoted FROM the policy. Byte-identical to
                        `evidence_text` for 54.6% of points -- it is NOT a summary.
      extra.summary     ToS;DR's own one-line summary of the practice, 93.9% populated.
                        This is the field that was missing from the claim entirely.
      labels            the case title; covers the 37 points where `summary` is null.
      case_description  a per-case template, shared by every point in that case.
      evidence_text     the volunteer's copied sentence, joined on point_id.

    Which of these compose the CLAIM is a parameter, because the answer is not obvious:
    swapping case_description for summary measured slightly WORSE on the spine arm, so the
    composition is something to test per corpus rather than reason about.

    Clause alignment always uses evidence_text (falling back to `text`), because that is
    policy language on both sides.
    """
    ev: dict[int, dict] = {}
    if evidence.exists():
        for line in evidence.read_text(errors="replace").splitlines():
            if line.strip():
                r = json.loads(line)
                ev[r["point_id"]] = r
    stale: dict[int, str] = {}
    if staleness.exists():
        s = pd.read_csv(staleness)
        stale = {int(p): str(v) for p, v in zip(s.point_id, s.verdict) if pd.notna(p)}

    # Services whose scraped file is not the legal document at all. Their GT cannot be
    # compared to anything: the model was never shown the text those points describe.
    # Reviewed by hand, never inferred -- see the config's own note on why the automated
    # screen was rejected.
    excluded: set[str] = set()
    if EXCLUDED_SERVICES.exists():
        cfg = json.loads(EXCLUDED_SERVICES.read_text())
        excluded = {norm_service(e["service"]) for e in cfg.get("excluded", [])}

    df = pd.read_parquet(split)
    out = []
    for _, r in df.iterrows():
        if norm_service(r["service_name"]) not in services:
            continue
        extra = r["extra"] if isinstance(r["extra"], dict) else json.loads(r["extra"])
        # The claim is ToS;DR's own SUMMARY plus their quoted sentence. `summary` was absent
        # from the claim entirely until now, and it is the only field written in their words
        # ABOUT the practice: `text` is the quoted document sentence (byte-identical to
        # `evidence_text` for 54.6% of points) and `case_description` is a template shared by
        # every point in a case. The old claim therefore compared our summary against their
        # raw policy text plus boilerplate -- not like with like. `labels` carries the case
        # title and covers the 37 points where `summary` is null.
        try:
            case_title = ", ".join(str(x) for x in list(r.get("labels")))
        except Exception:
            case_title = ""
        summary = str(extra.get("summary") or "").strip() or case_title
        # Composition is a FLAG, not a decision baked into the code. The first attempt at
        # "fixing" this swapped case_description for summary in one edit and the result came
        # out slightly WORSE (coverage 57.09% -> 56.72%, separation 0.0915 -> 0.0867) -- but
        # two things had changed at once, so the measurement could not say which. Anything
        # that alters what gets compared has to be separable.
        parts = {"summary": summary, "text": str(r["text"] or ""),
                 "case_description": str(extra.get("case_description") or "")}
        claim = " ".join(x for x in (parts.get(f, "") for f in claim_fields) if x.strip())
        pid = extra.get("point_id")
        out.append({"service": norm_service(r["service_name"]), "claim": claim,
                    "summary": summary,
                    "text": str(r["text"] or ""), "polarity": str(r["polarity"] or ""),
                    "topic_id": extra.get("topic_id"), "case_id": extra.get("case_id"),
                    "point_id": pid,
                    "evidence_text": (ev.get(pid) or {}).get("evidence_text") or "",
                    # NO LEGAL DOC outranks the staleness verdict: if we never supplied the
                    # document, whether ToS;DR's quote is current is beside the point.
                    "doc_verdict": ("NO LEGAL DOC"
                                    if norm_service(r["service_name"]) in excluded
                                    else stale.get(pid, "UNKNOWN"))})
    return out


def load_findings(run_dir: Path) -> list[dict]:
    out = []
    for line in (run_dir / "findings.jsonl").read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        f = json.loads(line)
        claim = " ".join(x for x in [str(f.get("title") or ""),
                                     str(f.get("explanation") or "")] if x.strip())
        # ALL the quotes, not just the one Stage B kept. When N candidates about one clause
        # merge into a finding, Stage B keeps one quote and discards the rest -- but every
        # one of them is a sentence that drove the judgment, and ToS;DR may have cited any
        # of them. Comparing only the kept quote throws away 24.1% of the evidence on this
        # arm (findings with more than one parent, up to 6).
        srcq = f.get("source_evidence_quotes") or {}
        quotes = [str(f.get("evidence_quote") or "")]
        if isinstance(srcq, dict):
            quotes += [str(v) for v in srcq.values()]
        seen, quote_set = set(), []
        for q in quotes:
            k = " ".join(q.split()).lower()
            if k and k not in seen:
                seen.add(k)
                quote_set.append(q)
        out.append({"service": norm_service(f.get("service_name")), "claim": claim,
                    "title": str(f.get("title") or ""),
                    "judgment": str(f.get("judgment") or "").lower(),
                    "category": f.get("category"), "finding_id": f.get("finding_id"),
                    "quote": str(f.get("evidence_quote") or ""),
                    "quote_set": quote_set})
    return out


def best_quote_overlap(find: dict, gt_text: str) -> dict:
    """Highest content-word containment between ANY of a finding's quotes and ToS;DR's.

    Returns the score, which of our quotes achieved it, and how many we had. Scoring only
    the kept quote asks "did Stage B happen to keep the sentence ToS;DR cited", which is a
    question about the merge, not about the model. The whole set asks the question we mean:
    did the model read that sentence at all.

    Soft, not exact. Stage B abridges with ellipsis (#80) and ToS;DR's copy carries HTML
    residue, so byte-equality would reject genuine pairs; containment survives both.
    """
    qs = find.get("quote_set") or [find.get("quote") or ""]
    best, which = 0.0, ""
    for q in qs:
        ov = clause_overlap(q, gt_text)
        if ov > best:
            best, which = ov, q
    return {"clause_overlap": best, "matched_quote": which, "n_quotes": len(qs)}


def embed(texts: list[str], model_path: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_path, device="cpu")
    v = m.encode(texts, batch_size=64, convert_to_numpy=True,
                 normalize_embeddings=True, show_progress_bar=False)
    return v


def kappa(a: list, b: list) -> float | None:
    """Cohen's kappa: agreement beyond what the two label distributions give by chance.
    A majority baseline only uses ToS;DR's distribution; kappa uses the model's too, so
    a model that labels nearly everything 'bad' cannot look good by matching a 'bad'-heavy
    record."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else None


def case_recall(gts: list[dict], pairs: list[dict]) -> dict:
    """Recall over ToS;DR CASES rather than points: did the reader cover the practice at
    all? A service can carry several points of one case (different sentences, same
    practice); point recall charges a miss for each, which a consumer would not."""
    live = [g for g in gts if g["doc_verdict"] not in UNCOMPARABLE]
    key = lambda g: (g["service"], str(g["case_id"]))
    cases = {key(g) for g in live}
    hit = {(p["g_service"], str(p["g_case_id"])) for p in pairs
           if p["g_doc_verdict"] not in UNCOMPARABLE}
    return {"n_cases_live": len(cases),
            "case_recall_live": len(hit & cases) / len(cases) if cases else None}


def embed_claims(finds: list[dict], gts: list[dict], embedder: str) -> np.ndarray:
    """Cosine matrix findings x GT points. e5 models are trained with a role prefix and
    degrade without one; "query: " on both sides is their documented symmetric setting."""
    model_path = EMBEDDERS.get(embedder, embedder)
    pre = "query: " if "e5" in Path(model_path).name.lower() else ""
    F = embed([pre + f["claim"] for f in finds], model_path)
    G = embed([pre + g["claim"] for g in gts], model_path)
    return F @ G.T                                     # cosine, both normalised


def null_mask(finds: list[dict], gts: list[dict], kind: str) -> np.ndarray:
    """Which (finding, point) cells count as known non-matches for calibration.

    cross-service  every pair from different services -- the original null.
    cross-case     the same, minus pairs whose ToS;DR case also occurs in the finding's
                   OWN service. ToS;DR reuses one case ("terms may change without notice")
                   across many services, so a finding from service A that states that case
                   genuinely is the same practice as service B's point. Counting those as
                   coincidences puts real matches in the null, which raises the threshold
                   and shrinks the separation it reports.
    """
    f_svc = np.array([f["service"] for f in finds])
    g_svc = np.array([g["service"] for g in gts])
    m = f_svc[:, None] != g_svc[None, :]
    if kind == "cross-service":
        return m
    if kind != "cross-case":
        raise ValueError(f"unknown null {kind!r}")
    cases: dict[str, set] = collections.defaultdict(set)
    for g in gts:
        cases[g["service"]].add(str(g["case_id"]))
    g_case = [str(g["case_id"]) for g in gts]
    shared = np.array([[c in cases[s] for c in g_case] for s in f_svc])
    return m & ~shared


def assign_pairs(finds: list[dict], gts: list[dict], S: np.ndarray, same: np.ndarray,
                 thr: float, args) -> tuple[list[dict], set, set, int]:
    """Both matching passes. Returns (pairs, used finding idx, used GT idx, n first-pass).

    Separate from match() so a variant (another threshold, assignment, or embedder) runs
    the identical pairing logic rather than a reimplementation that drifts from it.
    """
    # -- one-to-one assignment within each service ----------------------------------------
    # A ToS;DR point and a finding each match at most once: without that, one broad finding
    # ("the service collects data") soaks up a dozen points and the coverage number becomes
    # an artefact of its vagueness. Greedy takes the best remaining pair each time; the
    # Hungarian method maximises the summed similarity over the whole service instead,
    # which can trade one strong pair for two good ones.
    pairs, used_f, used_g = [], set(), set()
    cand = [(S[i, j], i, j) for i in range(len(finds)) for j in range(len(gts))
            if same[i, j] and S[i, j] >= thr]
    if getattr(args, "assignment", "greedy") == "hungarian":
        from scipy.optimize import linear_sum_assignment
        chosen = []
        for svc in sorted({finds[i]["service"] for _, i, _ in cand}):
            fi = sorted({i for _, i, _ in cand if finds[i]["service"] == svc})
            gj = sorted({j for _, _, j in cand if gts[j]["service"] == svc})
            sub = S[np.ix_(fi, gj)]
            # Below-threshold cells may not be chosen: give them a weight of 0 against
            # positive above-threshold weights, and drop any that get picked anyway.
            w = np.where(sub >= thr, sub, 0.0)
            r, c = linear_sum_assignment(-w)
            chosen += [(S[fi[a], gj[b]], fi[a], gj[b]) for a, b in zip(r, c)
                       if sub[a, b] >= thr]
        cand = chosen
    for s, i, j in sorted(cand, key=lambda t: -t[0]):
        if i in used_f or j in used_g:
            continue
        used_f.add(i); used_g.add(j)
        pairs.append({"score": float(s),
                      # against evidence_text -- the sentence ToS;DR copied OUT OF the
                      # policy. `text` is the point title, a paraphrased summary, so
                      # scoring our verbatim quote against it understates alignment.
                      # Fall back to `text` only for the 6.1% of points with no quote.
                      **best_quote_overlap(finds[i],
                                           gts[j]["evidence_text"] or gts[j]["text"]),
                      **{f"f_{k}": v for k, v in finds[i].items()},
                      **{f"g_{k}": v for k, v in gts[j].items()}})

    # -- second pass: recover pairs the embedder could not see --------------------------
    # clause_overlap is independent of the embedding -- the cosine matcher never reads it.
    # So an unmatched GT point whose cited sentence CONTAINS one of our evidence quotes is
    # a real pair the first pass missed, whatever its cosine was. Measured on the spine
    # arm: 40 such points, 26 of them below the cosine threshold entirely. The dominant
    # cause is that ToS;DR's evidence_text is often a sub-clause fragment -- "(with a right
    # to sublicense)" scores 0.089 against our finding about the licence grant it belongs
    # to, because a fragment carries no standalone meaning for a sentence embedder.
    #
    # Deliberately NOT symmetric with the first pass: this admits many-to-one, because one
    # consolidated finding legitimately covers several ToS;DR sub-clause points. The quote
    # containment requirement is what makes that safe -- a vague finding cannot contain a
    # specific sentence, which is the failure the 1-1 rule existed to prevent.
    n_primary = len(pairs)
    for j in range(len(gts)):
        if j in used_g:
            continue
        ev = gts[j]["evidence_text"] or gts[j]["text"]
        if not ev.strip():
            continue
        best_ov, best_i = 0.0, None
        for i in range(len(finds)):
            if not same[i, j]:
                continue
            ov = best_quote_overlap(finds[i], ev)["clause_overlap"]
            if ov > best_ov:
                best_ov, best_i = ov, i
        if best_i is not None and best_ov >= args.min_quote_recover:
            used_g.add(j)
            # also mark the finding used: it IS matched now, so it must not also be
            # reported as "model only". Many-to-one still works because the loop gates on
            # `j in used_g`, never on `i in used_f`.
            used_f.add(best_i)
            pairs.append({"score": float(S[best_i, j]), "match_pass": "quote",
                          **best_quote_overlap(finds[best_i], ev),
                          **{f"f_{k}": v for k, v in finds[best_i].items()},
                          **{f"g_{k}": v for k, v in gts[j].items()}})
    for p in pairs:
        p.setdefault("match_pass", "cosine")
        # `match_basis` names WHICH evidence supports the pair, independently of which pass
        # produced it: a cosine pair whose quotes also overlap is corroborated twice, and a
        # cosine pair with no quote overlap rests on claim wording alone. The pass tells you
        # how we found it; the basis tells you how much to trust it.
        strong = p.get("clause_overlap", 0.0) >= args.min_clause_overlap
        p["match_basis"] = ("both" if p["match_pass"] == "cosine" and strong
                            else "quote" if p["match_pass"] == "quote" or strong
                            else "claim")
    return pairs, used_f, used_g, n_primary


def load_service_list(path: Path) -> list[str]:
    """The fixed evaluation service list from a services.json (key ``services``)."""
    data = json.loads(Path(path).read_text())
    names = data["services"] if isinstance(data, dict) else data
    return sorted({norm_service(s) for s in names})


def match(args) -> int:
    run = Path(args.run_dir)
    finds = load_findings(run)
    fixed = getattr(args, "services_json", None)
    no_finding_services: list[str] = []
    if fixed:
        # The denominator is the fixed list, not whichever services happen to have a
        # finding. Without this a service with zero findings drops out of recall
        # silently, which flatters exactly the arm that failed on it.
        listed = load_service_list(Path(fixed))
        outside = sorted({f["service"] for f in finds} - set(listed))
        if outside:
            print(f"WARNING: findings of {len(outside)} service(s) not in "
                  f"{fixed} are ignored: {outside}")
            finds = [f for f in finds if f["service"] in set(listed)]
        services = set(listed)
        no_finding_services = sorted(services - {f["service"] for f in finds})
    else:
        services = {f["service"] for f in finds}
    gts = load_gt(Path(args.split), services, Path(args.evidence), Path(args.staleness),
                  tuple(f.strip() for f in args.gt_claim_fields.split(",") if f.strip()))
    if not gts:
        raise SystemExit("no ground-truth rows for this run's services")
    if fixed:
        no_gt = sorted(services - {g["service"] for g in gts})
        if no_gt:
            print(f"WARNING: {len(no_gt)} listed service(s) have no ground-truth rows "
                  f"in {args.split}: {no_gt}")

    print(f"run       : {run.name}")
    print(f"findings  : {len(finds)} across {len(services)} services")
    print(f"gt points : {len(gts)}")
    if fixed:
        n_pts = sum(1 for g in gts if g["service"] in set(no_finding_services))
        print(f"services  : fixed list {fixed}; {len(no_finding_services)} with no "
              f"findings, their {n_pts} point(s) count as unmatched: "
              f"{no_finding_services}")

    model_path = EMBEDDERS.get(args.embedder, args.embedder)
    print(f"embedder  : {args.embedder} ({model_path})\n")
    S = embed_claims(finds, gts, args.embedder)

    f_svc = np.array([f["service"] for f in finds])
    g_svc = np.array([g["service"] for g in gts])
    same = f_svc[:, None] == g_svc[None, :]
    real_scores = S[same]
    nmask = null_mask(finds, gts, args.null)
    if fixed and no_finding_services:
        # Calibrate on the same cells as without the flag: the points of a service with
        # no findings enter the denominator only, never the null, so the threshold for
        # the services that do have findings is unchanged by adding them.
        nmask = nmask & ~np.isin(g_svc, no_finding_services)[None, :]
    null_scores = S[nmask]  # known non-matches

    # -- calibration ---------------------------------------------------------------------
    thr = float(np.percentile(null_scores, args.null_percentile))
    print(f"NULL ({args.null}, n={null_scores.size}): mean {null_scores.mean():.3f}  "
          f"p{args.null_percentile} {thr:.3f}  max {null_scores.max():.3f}")
    print(f"REAL (same-service,  n={real_scores.size}): mean {real_scores.mean():.3f}  "
          f"p90 {np.percentile(real_scores, 90):.3f}  max {real_scores.max():.3f}")
    sep = real_scores.mean() - null_scores.mean()
    print(f"separation (real mean - null mean): {sep:+.3f}\n")
    if sep < 0.02:
        print("ABORT: same-service pairs score no higher than cross-service ones. The "
              "embedding does not distinguish a real claim pair from a coincidence on this "
              "data, so no threshold makes the output meaningful.")
        return 1

    pairs, used_f, used_g, n_primary = assign_pairs(finds, gts, S, same, thr, args)
    n_recovered = len(pairs) - n_primary

    gen_only = [finds[i] for i in range(len(finds)) if i not in used_f]
    gt_only = [gts[j] for j in range(len(gts)) if j not in used_g]

    print(f"MATCHED        {len(pairs):5}  ({len(pairs)/len(gts):.1%} of GT points, "
          f"{len(pairs)/len(finds):.1%} of findings)")
    print(f"  of which     {n_primary:5}  by claim similarity (cosine, 1-to-1)")
    print(f"               {n_recovered:5}  recovered by quote containment "
          f"(overlap >= {args.min_quote_recover}), invisible to the embedder")
    print(f"generated-only {len(gen_only):5}  (model found, ToS;DR did not record)")
    print(f"gt-only        {len(gt_only):5}  (ToS;DR recorded, model did not surface)\n")

    # -- staleness: which GT points could the model even have found? -----------------------
    # A ToS;DR point whose cited sentence is no longer anywhere in the document we supplied
    # is not a miss -- the model could not have found a sentence that is not there. Counting
    # it as a miss measures ToS;DR's update lag, not the model. So coverage is reported
    # twice and neither number is allowed to stand alone.
    n_stale_gt = sum(1 for g in gts if g["doc_verdict"] in UNCOMPARABLE)
    if n_stale_gt:
        live = [g for g in gts if g["doc_verdict"] not in UNCOMPARABLE]
        live_matched = sum(1 for p in pairs if p["g_doc_verdict"] not in UNCOMPARABLE)
        stale_only = sum(1 for g in gt_only if g["doc_verdict"] in UNCOMPARABLE)
        n_absent = sum(1 for g in gts if g["doc_verdict"] == "ABSENT")
        n_nodoc = sum(1 for g in gts if g["doc_verdict"] == "NO LEGAL DOC")
        print(f"DOCUMENT ALIGNMENT: {n_stale_gt} of {len(gts)} GT points describe text the "
              f"model was never shown")
        print(f"  {n_absent:4} cite a sentence no longer in the document (policy changed)")
        print(f"  {n_nodoc:4} belong to a service whose scraped file is not the policy "
              f"at all")
        print(f"  GT coverage, all points        {len(pairs)/len(gts):5.1%}")
        print(f"  GT coverage, live points only  {live_matched/len(live):5.1%}  "
              f"<- the model was capable of finding these")
        print(f"  of the {len(gt_only)} unmatched GT points, {stale_only} are stale "
              f"({stale_only/max(len(gt_only),1):.1%} of apparent misses are not misses)\n")

    # -- judgment agreement on matched pairs ----------------------------------------------
    # Reported three ways because the 4-way and the coarse collapse answer different
    # questions, and because a majority-class baseline is the only thing that makes either
    # number interpretable.
    exact = sum(p["f_judgment"] == p["g_polarity"] for p in pairs)
    coarse = {"bad": "adverse", "blocker": "adverse", "neutral": "neutral", "good": "good"}
    coarse_ok = sum(coarse.get(p["f_judgment"]) == coarse.get(p["g_polarity"])
                    for p in pairs)
    # Defined unconditionally: these are read by the summary write below, and a name that
    # only exists on the happy path is how the last two crashes in this codebase happened.
    base = ex_a = co_a = b_a = None
    cbase = cb_a = k_ex = k_co = k_co_a = None
    # Same-clause AND still-in-the-document. Both filters are about the same thing: a
    # judgment comparison is only meaningful when the two sides are grading text that
    # actually exists and is actually the same text.
    aligned: list[dict] = [p for p in pairs
                           if p["clause_overlap"] >= args.min_clause_overlap
                           and p["g_doc_verdict"] not in UNCOMPARABLE]
    if pairs:
        gt_dist = collections.Counter(p["g_polarity"] for p in pairs)
        base = max(gt_dist.values()) / len(pairs)
        # The 4-way baseline is NOT the baseline for coarse agreement: collapsing bad and
        # blocker into "adverse" makes the majority class larger, so comparing coarse
        # agreement with the 4-way baseline flatters it. Each figure gets its own.
        cbase = (max(collections.Counter(coarse.get(p["g_polarity"]) for p in pairs).values())
                 / len(pairs))
        k_ex = kappa([p["f_judgment"] for p in pairs], [p["g_polarity"] for p in pairs])
        k_co = kappa([coarse.get(p["f_judgment"]) for p in pairs],
                     [coarse.get(p["g_polarity"]) for p in pairs])
        print(f"JUDGMENT on {len(pairs)} matched pairs")
        print(f"  exact 4-way agreement      {exact/len(pairs):.1%}   "
              f"baseline {base:.1%}   kappa {k_ex:+.3f}")
        print(f"  coarse (adverse/neutral/good) {coarse_ok/len(pairs):.1%}   "
              f"baseline {cbase:.1%}   kappa {k_co:+.3f}")
        print(f"  majority-class baseline    {base:.1%}  <- 4-way; beat this or the number is noise")
        print()
        cm = collections.Counter((p["g_polarity"], p["f_judgment"]) for p in pairs)
        hdr = "GT vs model"
        print("  " + hdr.ljust(12) + "".join(f"{l:>9}" for l in LABELS))
        for g in LABELS:
            row = "".join(f"{cm.get((g, m), 0):9}" for m in LABELS)
            print(f"  {g:12}{row}")

        # The number above mixes two populations. Split it: a judgment comparison is only
        # a judgment comparison when both sides are looking at the same sentence.
        if len(aligned) >= 20:
            ex_a = sum(p["f_judgment"] == p["g_polarity"] for p in aligned) / len(aligned)
            co_a = sum(coarse.get(p["f_judgment"]) == coarse.get(p["g_polarity"])
                       for p in aligned) / len(aligned)
            b_a = max(collections.Counter(p["g_polarity"] for p in aligned).values()) / len(aligned)
            cb_a = (max(collections.Counter(coarse.get(p["g_polarity"])
                                            for p in aligned).values()) / len(aligned))
            k_co_a = kappa([coarse.get(p["f_judgment"]) for p in aligned],
                           [coarse.get(p["g_polarity"]) for p in aligned])
            print(f"\n  SAME-CLAUSE subset (clause_overlap >= {args.min_clause_overlap}), "
                  f"n={len(aligned)}")
            # Was `coarse - b_a`, with b_a the 4-way baseline: the margin printed here
            # overstated coarse agreement by the size of the blocker class.
            print(f"    exact {ex_a:.1%} (baseline {b_a:.1%})   coarse {co_a:.1%} "
                  f"(baseline {cb_a:.1%}, {co_a - cb_a:+.1%}, kappa {k_co_a:+.3f})")
            print("    per-label precision (of the model's own label):")
            for m in ("adverse", "neutral", "good"):
                sub = [p for p in aligned if coarse.get(p["f_judgment"]) == m]
                if sub:
                    hit = sum(coarse.get(p["g_polarity"]) == m for p in sub)
                    print(f"      model says {m:8} n={len(sub):3}  ToS;DR agrees "
                          f"{hit/len(sub):5.1%}")

    out = Path(args.out or (run / "gt_match"))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs).to_csv(out / "matched_pairs.csv", index=False)
    pd.DataFrame(gen_only).to_csv(out / "generated_only.csv", index=False)
    pd.DataFrame(gt_only).to_csv(out / "gt_only.csv", index=False)
    # Keys added only with --services-json, so a run scored without it writes a
    # byte-identical summary to the one v3 shipped.
    fixed_keys = ({"services_json": str(fixed), "n_services": len(services),
                   "services_without_findings": no_finding_services,
                   "n_gt_in_services_without_findings": sum(
                       1 for g in gts if g["service"] in set(no_finding_services))}
                  if fixed else {})
    (out / "summary.json").write_text(json.dumps({
        **fixed_keys,
        "run": run.name, "embedder": args.embedder,
        "threshold": thr, "null_percentile": args.null_percentile,
        "null_mean": float(null_scores.mean()), "real_mean": float(real_scores.mean()),
        "separation": float(sep),
        "n_findings": len(finds), "n_gt": len(gts), "n_matched": len(pairs),
        "n_generated_only": len(gen_only), "n_gt_only": len(gt_only),
        "judgment_exact": exact / len(pairs) if pairs else None,
        "judgment_coarse": coarse_ok / len(pairs) if pairs else None,
        "majority_baseline": base if pairs else None,
        "min_clause_overlap": args.min_clause_overlap,
        "gt_claim_fields": args.gt_claim_fields,
        "n_gt_stale": n_stale_gt,
        "n_gt_live": len(gts) - n_stale_gt,
        "coverage_all_points": len(pairs) / len(gts) if gts else None,
        "coverage_live_points": (
            sum(1 for p in pairs if p["g_doc_verdict"] not in UNCOMPARABLE)
            / max(len(gts) - n_stale_gt, 1)) if gts else None,
        "n_same_clause": len(aligned) if pairs else 0,
        "same_clause_exact": ex_a if pairs and len(aligned) >= 20 else None,
        "same_clause_coarse": co_a if pairs and len(aligned) >= 20 else None,
        "same_clause_baseline": b_a if pairs and len(aligned) >= 20 else None,
        # Added 2026-10-28. `majority_baseline` and `same_clause_baseline` above are 4-way
        # and stay as they were for the exact figures; these are the like-for-like
        # baselines for the coarse ones, plus chance-corrected agreement.
        "coarse_majority_baseline": cbase,
        "same_clause_coarse_baseline": cb_a,
        "kappa_exact": k_ex, "kappa_coarse": k_co, "same_clause_kappa_coarse": k_co_a,
        "null": args.null, "assignment": args.assignment,
        "n_pairs_by_basis": dict(collections.Counter(p["match_basis"] for p in pairs)),
        **case_recall(gts, pairs),
    }, indent=2))
    print(f"\nwritten to {out}/")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default=str(GT_SPLIT))
    ap.add_argument("--embedder", default="minilm", help="minilm | legal-bert | <path>")
    ap.add_argument("--null-percentile", type=float, default=99.0,
                    help="operating threshold = this percentile of the cross-service null")
    ap.add_argument("--evidence", default=str(EVIDENCE),
                    help="ToS;DR point-level evidence quotes, joined on point_id")
    ap.add_argument("--staleness", default=str(STALENESS),
                    help="output of check_gt_staleness.py; GT points whose cited sentence "
                         "is ABSENT from our scrape are excluded from judgment agreement "
                         "and reported separately in coverage")
    ap.add_argument("--min-quote-recover", type=float, default=0.80,
                    help="second-pass threshold: an unmatched GT point is paired when its "
                         "cited sentence contains this fraction of one of our evidence "
                         "quotes. Independent of the embedder, so it recovers pairs cosine "
                         "cannot see; set high because it admits many-to-one")
    ap.add_argument("--gt-claim-fields", default="text,case_description",
                    help="comma-separated ToS;DR fields composing the matching claim, "
                         "from {summary,text,case_description}. Default reproduces the "
                         "numbers in the shipped reports.")
    ap.add_argument("--min-clause-overlap", type=float, default=0.50,
                    help="a pair counts as SAME-CLAUSE, and so as a real judgment "
                         "comparison, when the evidence quote and the ToS;DR text share "
                         "this fraction of the shorter side's content words")
    ap.add_argument("--null", default="cross-service", choices=("cross-service", "cross-case"),
                    help="which pairs calibrate the threshold; see null_mask()")
    ap.add_argument("--assignment", default="greedy", choices=("greedy", "hungarian"),
                    help="first-pass one-to-one assignment within each service")
    ap.add_argument("--out", default=None)
    ap.add_argument("--services-json", default=None,
                    help="JSON file whose `services` list fixes the services in the "
                         "recall denominator (v4: data_v4/splits/v4_25/services.json). "
                         "A listed service with points but no findings contributes its "
                         "points as unmatched. Default: the services that have findings, "
                         "as in v3")
    return match(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
