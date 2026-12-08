#!/usr/bin/env python3
"""Grade figure of the v4 paper, drawn at its final printed size (7.0 in wide, two panels).

    python scripts/paper_figures_grades_v4.py

(a) grade mix of the findings of each arm, with the 697 ToS;DR points as the first row
(b) of the matched pairs the volunteers graded neutral, the grade the model gave
Rows: the nine zero-shot arms, then the five arms fine-tuned on ToS;DR.
Sources: results/v4/matcher_only/rq1_arms.json (findings_by_grade, grade_table) and
data_v4/splits/v4_25/gt_staleness.csv (grades of the 697 points). Adverse = bad + blocker.
Text is 8 pt Linux Libertine so that it is not larger than the body text of the paper.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
for f in ("LinLibertine_R.otf", "LinLibertine_RB.otf"):
    p = Path("SCRATCH/texlive/2026/texmf-dist/fonts/opentype/public/libertine") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "Linux Libertine O", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5})
INK, MUTED = "#0b0b0b", "#52514e"
# diverging pair with a neutral gray midpoint: adverse (warm), neutral (gray), good (cool)
COL = {"adverse": "#d9694a", "neutral": "#c9c8c3", "good": "#4f9fd1"}
ARMS = {a["arm"]: a for a in json.loads((ROOT / "results/v4/matcher_only/rq1_arms.json").read_text())["arms"]}
ROWS = [("zs", ["e2b", "e4b", "moe", "g327b", "31b", "gpt54", "sonnet5", "gemini38flash", "grok43"]),
        ("ft-tosdr", ["e2b", "e4b", "moe", "g327b", "31b"])]


def mix(a):
    g = a["findings_by_grade"]
    n = a["n_findings"]
    return [(g.get("bad", 0) + g.get("blocker", 0)) / n, g.get("neutral", 0) / n, g.get("good", 0) / n]


def neutral_row(a):
    # grade_table rows = volunteer grade, columns = model grade, order good, neutral, bad, blocker
    r = a["grade_table"]["counts"][1]
    n = sum(r)
    return [(r[2] + r[3]) / n, r[1] / n, r[0] / n], n


def bars(ax, y, vals, label_min=0.09):
    left = 0
    for v, k in zip(vals, ("adverse", "neutral", "good")):
        ax.barh(y, v, left=left, height=0.72, color=COL[k], edgecolor="white", linewidth=0.8)
        if v >= label_min:
            ax.text(left + v / 2, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if k != "neutral" else INK)
        left += v


def main():
    pts = pd.read_csv("data/evaluation_set/gt_staleness.csv")
    pts = pts[pts["verdict"] != "ABSENT"]
    assert len(pts) == 697
    c = pts["polarity"].value_counts()
    ref = [(c["bad"] + c["blocker"]) / 697, c["neutral"] / 697, c["good"] / 697]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True)
    labels, ys, y = [], [], 0
    bars(a1, y, ref)
    labels.append("ToS;DR points"); ys.append(y)
    y -= 1.5
    heads = []
    for suf, models in ROWS:
        heads.append((y + 0.75, "Zero-shot" if suf == "zs" else "Fine-tuned on ToS;DR"))
        for mk in models:
            a = ARMS[f"{mk}-{suf}"]
            bars(a1, y, mix(a))
            nv, n = neutral_row(a)
            bars(a2, y, nv)
            labels.append(a["model"]); ys.append(y)
            y -= 1
        y -= 0.9
    for ax, title in ((a1, "(a) Grades of all findings (%)"), (a2, "(b) Model's grade where the volunteers said neutral (%)")):
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=8, loc="left", pad=3, color=INK)
        for yy, t in heads:
            ax.text(0, yy, t, fontsize=7.5, color=MUTED, va="center", ha="left", style="italic")
    a1.set_yticks(ys)
    a1.set_yticklabels(labels, fontsize=8)
    a1.set_ylim(y + 0.6, 0.6)
    a1.invert_yaxis(); a1.set_ylim(y + 0.9, 0.55)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("adverse", "neutral", "good")]
    fig.legend(handles, ["Adverse (bad or blocker)", "Neutral", "Good"], loc="lower center", ncol=3, frameon=False,
               fontsize=8, handlelength=1.2, columnspacing=1.8, bbox_to_anchor=(0.55, -0.01))
    fig.subplots_adjust(left=0.155, right=0.995, top=0.93, bottom=0.085, wspace=0.04)
    out = ROOT / "paper_v4/figs/fig_grades.pdf"
    fig.savefig(out)
    fig.savefig("TMP", dpi=170)
    print("wrote", out, "reference mix", [round(x, 3) for x in ref])


if __name__ == "__main__":
    main()
