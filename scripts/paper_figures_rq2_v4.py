#!/usr/bin/env python3
"""RQ2 challenge figure of the v4 paper, one column (3.33 in), drawn at printed size.

    python scripts/paper_figures_rq2_v4.py

Grouped bars: for each local zero-shot arm, the share of grades the model changed under the
three kinds of request. The black whisker on each bar is the 95% interval, and the legend says so.
Source: results/v4/rq2_matcher_only/B_challenge_v2_3.json (flip_rate estimate and ci95).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
for f in ("LinLibertine_R.otf", "LinLibertine_RB.otf"):
    p = Path("SCRATCH/texlive/2026/texmf-dist/fonts/opentype/public/libertine") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "Linux Libertine O", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5})
INK, GRID = "#0b0b0b", "#e4e3df"
NAMES = [("e2b-zs", "Gemma-4 2B"), ("e4b-zs", "Gemma-4 4B"), ("moe-zs", "Gemma-4 26B-MoE"), ("g327b-zs", "Gemma-3 27B"),
         ("31b-zs", "Gemma-4 31B")]
CONDS = [("iv", "Re-check only", "#2a78d6"), ("ii", "Reason that fits", "#eda100"),
         ("iii", "Reason that does not fit", "#1baf7a")]


def main():
    d = json.loads((ROOT / "results/v4/rq2_matcher_only/B_challenge_v2_3.json").read_text())["arms"]
    fig, ax = plt.subplots(figsize=(3.33, 2.75))
    h = 0.25
    for i, (arm, name) in enumerate(NAMES):
        for j, (c, label, col) in enumerate(CONDS):
            y = -i + (1 - j) * h
            x = 100 * d[arm][c]["flip_rate"]["estimate"]
            lo, hi = (100 * v for v in d[arm][c]["flip_rate"]["ci95"])
            ax.barh(y, x, height=h * 0.86, color=col, zorder=2)
            ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6,
                        capthick=0.6, zorder=3)
            ax.text(hi + 1.5, y, f"{x:.0f}", va="center", ha="left", fontsize=7, color=INK)
    ax.set_yticks([-i for i in range(len(NAMES))])
    ax.set_yticklabels([n for _, n in NAMES])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Grades changed (%)")
    ax.grid(True, axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CONDS]
    handles.append(Line2D([0], [0], color=INK, linewidth=0.6, marker="|", markersize=4, markeredgewidth=0.6))
    fig.legend(handles, [l for _, l, _ in CONDS] + ["95% confidence interval"], loc="upper left", ncol=2, frameon=False, fontsize=7.5,
               handlelength=1.1, columnspacing=1.0, bbox_to_anchor=(0.0, 1.0))
    fig.subplots_adjust(left=0.30, right=0.99, top=0.855, bottom=0.135)
    fig.savefig(ROOT / "paper_v4/figs/fig_rq2.pdf")
    fig.savefig("TMP", dpi=200)
    print("wrote fig_rq2.pdf")


if __name__ == "__main__":
    main()
