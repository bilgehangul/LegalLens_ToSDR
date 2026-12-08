#!/usr/bin/env python3
"""LaTeX tables of the v4 paper, written from the matcher-only result files.

    python scripts/paper_tables_v4.py

Reads results/v4/matcher_only/rq1_arms.json and writes paper_v4/tables/tab_arms.tex.
Every cell is a value of that file; nothing is typed by hand.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = json.loads((ROOT / "results/v4/matcher_only/rq1_arms.json").read_text())["arms"]
OUT = ROOT / "paper_v4/tables"
GROUPS = [("zero-shot", "Zero-shot"), ("RAG", "RAG"), ("FT-ToS;DR", r"FT-\tosdr{}"), ("FT-aug", "FT-aug"), ("FT-aux", "FT-aux")]


def pct(x):
    return f"{100 * x:.1f}"


def ci(a, k):
    lo, hi = a["ci95"][k]
    return f"{pct(a[k])} {{\\scriptsize[{pct(lo)}, {pct(hi)}]}}"


def row(a, name):
    h = a["health"]
    mark = r"\textsuperscript{\dag}" if h["documents_not_parsed"] else ""
    return (f"{name}{mark} & {a['n_findings']:,} & {ci(a, 'coverage')} & {ci(a, 'matched_share')} & "
            f"{a['graded_pairs']} & {ci(a, 'exact')} & {a['kappa_four_grades']:.2f} & {pct(a['neutral_graded_adverse'])} \\\\")


def main():
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize",
         r"\caption{All 29 arms, with 95\% intervals in brackets.}",
         r"\label{tab:arms}",
         r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & Model & Findings & Coverage (\%) & Matched share (\%) & Pairs & Same grade (\%) & $\kappa$ & Neutral as adverse (\%) \\", r"\midrule"]
    for key, label in GROUPS:
        rows = [a for a in ARMS if a["hosting"] == "local" and a["approach"] == key]
        for i, a in enumerate(rows):
            lead = f"\\multirow{{{len(rows)}}}{{*}}{{{label}}}" if i == 0 else ""
            L.append(f"{lead} & {row(a, a['model'])}")
        L.append(r"\midrule")
    rows = [a for a in ARMS if a["hosting"] != "local"]
    for i, a in enumerate(rows):
        lead = f"\\multirow{{{len(rows)}}}{{*}}{{Hosted}}" if i == 0 else ""
        L.append(f"{lead} & {row(a, a['model'])}")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\smallskip", r"{\footnotesize \dag{} One to three documents of this run could not be parsed.}", r"\end{table}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_arms.tex").write_text("\n".join(L))
    print("wrote", OUT / "tab_arms.tex", "rows", len(ARMS))
    for a in ARMS:
        h = a["health"]
        if h["documents_not_parsed"] or h["responses_cut_at_output_cap"]:
            print(" ", a["arm"], "not parsed", h["documents_not_parsed"], "cut", h["responses_cut_at_output_cap"])


if __name__ == "__main__":
    main()
