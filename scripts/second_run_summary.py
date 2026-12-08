"""Second run of the Gemma-4 26B-MoE FT-aux arm, next to its first run.

The first run is the one reported in the tables. The second run has identical settings and is
reported in the text only. Reads the stored Stage A report and matcher summary of both runs and
writes results/v4/matcher_only/second_run_moe_ft_aux.{json,csv}.
"""
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def row(label, run_dir):
    run_dir = Path(run_dir)
    a = json.loads((run_dir / "stage_a_report.json").read_text())
    m = json.loads((run_dir / "gt_match_v2_3/summary.json").read_text())["many_to_one"]
    g = m["grade_agreement_all"]
    n_findings = sum(1 for l in (run_dir / "findings.jsonl").read_text().splitlines() if l.strip())
    return {
        "run": label, "run_folder": run_dir.name, "documents": a["documents"],
        "responses_cut_at_output_cap": a["truncated_responses"], "stage_a_candidates": a["candidates"],
        "findings": n_findings, "coverage": m["coverage_present_points"],
        "matched_share": m["share_findings_matched"], "graded_pairs": g["n"], "same_grade": g["exact"],
        "same_grade_if_always_most_common_grade": g["majority_baseline"],
    }


def main():
    reg = json.loads((REPO / "configs/v4/runs_v4.json").read_text())
    rows = []
    for s in reg["second_runs"]:
        first = next(a["run_dir"] for a in reg["arms"] if a["arm"] == s["arm"])
        rows += [row(f"{s['arm']}, first run (reported in the tables)", first),
                 row(f"{s['arm']}, second run", s["run_dir"])]
    out = REPO / "results/v4/matcher_only"
    (out / "second_run_moe_ft_aux.json").write_text(json.dumps(rows, indent=1))
    with open(out / "second_run_moe_ft_aux.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
