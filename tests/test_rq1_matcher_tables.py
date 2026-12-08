"""Tests for the matcher-only RQ1 tables (scripts/rq1_matcher_tables.py) and the cross-run
matcher (scripts/matcher_v2_cross.py).

No model is loaded. Tests that read run directories or the stored results are skipped when
those files are not on this machine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import matcher_v2_cross as X  # noqa: E402
import matcher_v2_lib as L  # noqa: E402
import rq1_matcher_tables as R  # noqa: E402

ARMS_JSON = REPO / "results/v4/matcher_only/rq1_arms.json"
PAIRED_JSON = REPO / "results/v4/matcher_only/rq1_paired.json"
CROSS_JSON = REPO / "results/v4/matcher_only/cross_model.json"
REGISTRY = REPO / "configs/v4/runs_v4.json"


def _arms() -> dict:
    if not ARMS_JSON.exists():
        pytest.skip("results/v4/matcher_only/rq1_arms.json not present")
    return json.loads(ARMS_JSON.read_text())


# ---- synthetic: the arithmetic -----------------------------------------------------------
def _counts(conf, cov=(3, 1), npres=(6, 4), mf=(2, 2), nf=(5, 5)):
    conf = np.array(conf, dtype=float)
    S = conf.shape[0]
    return {"npres": np.array(npres, float), "cov": np.array(cov, float), "cov_t1": np.array(cov, float),
            "nf": np.array(nf, float), "mf": np.array(mf, float), "conf": conf, "conf_t1": conf,
            "tiers": np.zeros((S, 3)), "fgr": np.ones((S, 5)), "noparse": np.zeros(S), "npairs": conf.sum(axis=(1, 2))}


def test_quantities_on_a_hand_table():
    # rows volunteer, columns model, order good, neutral, bad, blocker
    one = [[2, 0, 1, 0], [0, 1, 3, 0], [0, 1, 2, 0], [0, 0, 0, 0]]
    q = R.quantities(R.total(_counts([one, np.zeros((4, 4))])))
    assert q["coverage"] == pytest.approx(4 / 10)
    assert q["matched_share"] == pytest.approx(4 / 10)
    assert q["exact"] == pytest.approx(5 / 10)
    assert q["adverse_vs_not"] == pytest.approx((3 + 2) / 10)          # 3 not-adverse pairs agree, 2 adverse
    assert q["model_harsher"] == pytest.approx(4 / 10)
    assert q["model_softer"] == pytest.approx(1 / 10)
    assert q["neutral_graded_adverse"] == pytest.approx(3 / 4)
    assert q["good_graded_adverse"] == pytest.approx(1 / 3)
    vol = ["good"] * 3 + ["neutral"] * 4 + ["bad"] * 3
    mod = ["good", "good", "bad", "neutral", "bad", "bad", "bad", "neutral", "bad", "bad"]
    assert q["kappa_four_grades"] == pytest.approx(L.kappa(vol, mod))
    adv = lambda xs: [x in ("bad", "blocker") for x in xs]
    assert q["kappa_adverse_vs_not"] == pytest.approx(L.kappa(adv(vol), adv(mod)))


def test_draws_are_fixed_and_resample_whole_services():
    W = R.draws(25)
    assert W.shape == (R.N_BOOT, 25)
    assert (W.sum(axis=1) == 25).all()
    assert (W == R.draws(25)).all()


def test_empty_denominators_give_no_value_not_an_error():
    q = R.quantities(R.total(_counts([np.zeros((4, 4))] * 2, cov=(0, 0), npres=(0, 0), mf=(0, 0), nf=(0, 0))))
    assert np.isnan(q["coverage"]) and np.isnan(q["exact"]) and np.isnan(q["kappa_four_grades"])
    assert R.interval(np.array([np.nan, np.nan])) == [None, None]


# ---- stored results against the matcher's own summary --------------------------------------
@pytest.mark.parametrize("arm", ["e4b-zs", "31b-ft-tosdr", "gpt54-zs", "moe-rag"])
def test_table_equals_the_matcher_summary(arm):
    a = {x["arm"]: x for x in _arms()["arms"]}[arm]
    summary = Path(a["run_dir"]) / "gt_match_v2_3/summary.json"
    if not summary.exists():
        pytest.skip(f"{summary} not present")
    s = json.loads(summary.read_text())
    m = s["many_to_one"]
    assert a["coverage"] == pytest.approx(m["coverage_present_points"], abs=1e-12)
    assert a["points_matched"] == m["points_covered_present"]
    assert a["n_points_present"] == s["n_points_present"] == 697
    assert a["matched_share"] == pytest.approx(m["share_findings_matched"], abs=1e-12)
    assert a["n_findings"] == s["n_findings"]
    assert a["graded_pairs"] + a["pairs_without_parsed_grade"] == m["grade_agreement_all"]["n"]
    if a["pairs_without_parsed_grade"] == 0:
        assert a["exact"] == pytest.approx(m["grade_agreement_all"]["exact"], abs=1e-12)
        assert a["tier1_exact"] == pytest.approx(m["grade_agreement_same_passage"]["exact"], abs=1e-12)
    assert a["null"]["swap_share_points_matched"] == s["null_check"]["service_swap"]["share_points_matched"]


def test_every_arm_is_there_once_and_counts_add_up():
    d = _arms()
    reg = json.loads(REGISTRY.read_text())
    assert [a["arm"] for a in d["arms"]] == [a["arm"] for a in reg["arms"]]
    assert len(d["arms"]) == 29
    for a in d["arms"]:
        assert a["points_matched"] + a["points_missed"] == a["n_points_present"]
        assert a["findings_matched"] + a["findings_unmatched_not_evaluated"] == a["n_findings"]
        assert sum(sum(r) for r in a["grade_table"]["counts"]) == a["graded_pairs"]
        assert sum(a["pairs_by_tier"].values()) == a["matched_pairs_present"]
        assert sum(a["findings_by_grade"].values()) == a["n_findings"]


def test_intervals_contain_the_point_estimate():
    for a in _arms()["arms"]:
        for k, (lo, hi) in a["ci95"].items():
            if a[k] is None:
                continue
            assert lo <= a[k] <= hi, (a["arm"], k, lo, a[k], hi)


def test_flag_follows_the_two_percent_rule():
    for a in _arms()["arms"]:
        h = a["health"]
        assert h["flag_more_than_2pct_documents_not_parsed"] == (h["documents_not_parsed"] / h["documents"] > 0.02)


def test_paired_differences_are_differences_of_the_table():
    if not PAIRED_JSON.exists():
        pytest.skip("rq1_paired.json not present")
    arms = {a["arm"]: a for a in _arms()["arms"]}
    pairs = json.loads(PAIRED_JSON.read_text())["pairs"]
    assert sum(p["comparison"] == "approach vs zero-shot" for p in pairs) == 20
    for p in pairs:
        for k in R.PAIR_KEYS:
            assert p[k]["diff_b_minus_a"] == pytest.approx(arms[p["b"]][k] - arms[p["a"]][k], abs=1e-12)
            lo, hi = p[k]["ci95"]
            assert lo <= p[k]["diff_b_minus_a"] <= hi, (p["a"], p["b"], k)


# ---- cross-run matcher ---------------------------------------------------------------------
def _finding(fid, svc, doc, start, end, grade="bad"):
    return {"finding_id": fid, "service": svc, "doc_id": doc, "title": fid, "explanation": "", "grade": grade,
            "quote": "", "quote_set": [], "spans": [L.Span(doc, start, end, "exact", 100.0)] if end > start else []}


def test_cross_matcher_position_rule_on_synthetic_findings():
    A = [_finding("a1", "s", "d", 0, 100), _finding("a2", "s", "d", 500, 600, "good"), _finding("a3", "t", "d", 0, 100),
         _finding("a4", "s", "d", 0, 0)]
    B = [_finding("b1", "s", "d", 10, 110, "blocker"),      # same passage as a1
         _finding("b2", "s", "d", 520, 560, "good"),        # contained in a2
         _finding("b3", "s", "d", 590, 700),                # 10 shared characters with a2: too few
         _finding("b4", "s", "e", 0, 100)]                  # other document
    recs, s = X.match_position_only(A, B)
    got = {(r["a_finding_id"], r["b_finding_id"]): r["reason_code"] for r in recs if r["match"]}
    assert got == {("a1", "b1"): "T1_SAME_PASSAGE", ("a2", "b2"): "T1_CONTAINED_PASSAGE"}
    assert s["share_a_matched_in_b"] == pytest.approx(2 / 4)
    assert s["share_b_matched_in_a"] == pytest.approx(2 / 4)
    g = s["grade_agreement_all_pairs"]
    assert g["n"] == 2 and g["exact"] == pytest.approx(0.5) and g["adverse_vs_not"] == pytest.approx(1.0)
    assert g["b_harsher"] == pytest.approx(0.5)


def test_cross_matcher_never_pairs_two_services():
    A = [_finding("a1", "s", "d", 0, 100)]
    B = [_finding("b1", "t", "d", 0, 100)]
    recs, s = X.match_position_only(A, B)
    assert recs == [] and s["n_matched_pairs"] == 0


def test_cross_matcher_of_a_run_against_itself_matches_nearly_every_located_finding():
    if not REGISTRY.exists():
        pytest.skip("registry not present")
    runs, _ = X.load_registry()
    run = Path(runs["grok43-zs"]["run_dir"])          # the smallest first run
    if not (run / "findings.jsonl").exists():
        pytest.skip(f"{run} not present")
    F = X.load_located(run, X.listed_services())
    recs, s = X.match_position_only(F, F)
    located = {f["finding_id"] for f in F if f["spans"]}
    matched = {r["a_finding_id"] for r in recs if r["match"]}
    assert len(located) >= 0.9 * len(F)
    assert len(matched & located) >= 0.99 * len(located)
    own = {(r["a_finding_id"], r["b_finding_id"]) for r in recs if r["match"]}
    assert all((f, f) in own for f in matched)
    assert s["grade_agreement_one_to_one"]["exact"] == pytest.approx(1.0)


def test_cross_registry_lists_the_asked_pairs():
    if not REGISTRY.exists():
        pytest.skip("registry not present")
    _, pairs = X.load_registry()
    kinds = [k for k, _, _ in pairs]
    assert kinds.count("zero-shot") == 36 and kinds.count("approach") == 20
    assert all(a != b for _, a, b in pairs)


def test_cross_results_are_shares_and_use_the_fixed_cutoff():
    if not CROSS_JSON.exists():
        pytest.skip("cross_model.json not present")
    d = json.loads(CROSS_JSON.read_text())
    rule = json.loads((REPO / "configs/v4/matcher_v2_3_rule.json").read_text())
    assert d["similarity_cutoff"] == rule["similarity_cutoff"] and d["variant"] == rule["variant"]
    for p in d["pairs"]:
        assert 0 <= p["share_a_matched_in_b_tier1"] <= p["share_a_matched_in_b"] <= 1
        assert 0 <= p["share_b_matched_in_a_tier1"] <= p["share_b_matched_in_a"] <= 1
        assert sum(p["pairs_by_tier"].values()) == p["n_matched_pairs"]
