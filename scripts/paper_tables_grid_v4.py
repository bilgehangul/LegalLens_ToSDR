#!/usr/bin/env python3
"""Model-by-approach table of the v4 paper (shaded cells, provider marks in the row labels).

    python scripts/paper_tables_grid_v4.py

Reads results/v4/matcher_only/rq1_arms.json and writes paper_v4/tables/tab_grid.tex.
Every cell is a value of that file. The shade of a cell is a linear function of its value
within its block (coverage, same grade), so darker means higher.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {a["arm"]: a for a in json.loads((ROOT / "results/v4/matcher_only/rq1_arms.json").read_text())["arms"]}
APP = [("zs", "ZS"), ("rag", "RAG"), ("ft-tosdr", r"FT-\tosdr{}"), ("ft-aug", "FT-aug"), ("ft-aux", "FT-aux")]
MODELS = [("e2b", r"\logoGoogle", "Gemma-4 2B"), ("e4b", r"\logoGoogle", "Gemma-4 4B"),
          ("moe", r"\logoGoogle", "Gemma-4 26B-MoE"), ("g327b", r"\logoGoogle", "Gemma-3 27B"),
          ("31b", r"\logoGoogle", "Gemma-4 31B"), None,
          ("gpt54", r"\logoOpenAI", "GPT 5.4"), ("sonnet5", r"\logoClaude", "Claude Sonnet 5"),
          ("gemini38flash", r"\logoGemini", "Gemini 3.8 Flash"), ("grok43", r"\logoXAI", "Grok 4.3")]
BLOCKS = [("n_findings", "Findings", None), ("coverage", r"Coverage (\%)", "tabblue"), ("exact", r"Same grade (\%)", "tabgreen")]


def main():
    rng = {}
    for key, _, col in BLOCKS:
        v = [a[key] for a in ARMS.values()]
        rng[key] = (min(v), max(v))
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.6pt}",
         r"\caption{Findings, coverage, and grade agreement by model and approach.}", r"\label{tab:grid}",
         r"\begin{tabular}{l" + "rrrrr" * 3 + "}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{t}}}" for _, t, _ in BLOCKS) + r" \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-16}",
         "Model & " + " & ".join(" & ".join(n for _, n in APP) for _ in BLOCKS) + r" \\", r"\midrule"]
    for m in MODELS:
        if m is None:
            L.append(r"\midrule")
            continue
        mk, logo, name = m
        cells = []
        for key, _, col in BLOCKS:
            lo, hi = rng[key]
            for suf, _ in APP:
                a = ARMS.get(f"{mk}-{suf}")
                if a is None:
                    cells.append("")
                elif col is None:
                    cells.append(f"{a[key]:,}")
                else:
                    shade = round(8 + 62 * (a[key] - lo) / (hi - lo))
                    cells.append(f"\\cellcolor{{{col}!{shade}}}{100 * a[key]:.1f}")
        L.append(f"{logo}\\,{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (ROOT / "paper_v4/tables/tab_grid.tex").write_text("\n".join(L))
    print("wrote tab_grid.tex")


if __name__ == "__main__":
    main()
