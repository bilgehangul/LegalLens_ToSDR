"""CSV, Markdown, and LaTeX table export with significance footnote markers.

Functions:
    to_csv: Export DataFrame to CSV string.
    to_markdown: Export DataFrame to Markdown table string.
    to_latex: Export DataFrame to IEEE-formatted LaTeX table with booktabs,
              bold best values, and significance footnote markers.
    latex_escape: Escape LaTeX special characters.
"""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters in *text*."""
    # Order matters: & first so we don't double-escape \&
    specials = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]
    for char, replacement in specials:
        text = text.replace(char, replacement)
    return text


def to_csv(df: pd.DataFrame) -> str:
    """Export *df* to a CSV string."""
    buf = io.StringIO()
    df.to_csv(buf)
    return buf.getvalue()


def to_markdown(df: pd.DataFrame) -> str:
    """Export *df* to a Markdown table string (requires tabulate)."""
    return df.to_markdown()


def _format_value(val: Any, is_best: bool, footnote: str | None) -> str:
    """Format a single cell value for LaTeX output."""
    if pd.isna(val):
        s = "--"
    elif isinstance(val, float):
        s = f"{val:.4f}"
    else:
        s = str(val)

    if footnote:
        s = f"{s}{footnote}"
    if is_best:
        s = f"\\textbf{{{s}}}"
    return s


def to_latex(
    df: pd.DataFrame,
    caption: str = "Comparison",
    label: str = "tab:comparison",
    highlight_best: bool = True,
    significance_footnotes: dict[str, str] | None = None,
) -> str:
    """Export *df* to an IEEE-formatted LaTeX table.

    Parameters
    ----------
    df:
        DataFrame with run/group labels as index.
    caption:
        Table caption.
    label:
        LaTeX label for cross-referencing.
    highlight_best:
        If True, bold the best (max) value in each column.
    significance_footnotes:
        Dict mapping ``"{row_label}:{column_name}"`` to ``"*"``, ``"**"``,
        or ``"***"``.  Markers are appended to cell values and a legend is
        added after ``\\bottomrule``.
    """
    if significance_footnotes is None:
        significance_footnotes = {}

    ncols = len(df.columns)
    col_spec = "l" + "r" * ncols

    # Find best value per column (for highlighting)
    best_vals: dict[str, float] = {}
    if highlight_best:
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                best_vals[col] = df[col].max()

    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{latex_escape(caption)}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header row
    header_parts = [latex_escape(str(df.index.name or ""))]
    for col in df.columns:
        header_parts.append(latex_escape(str(col)))
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    # Data rows
    for row_label in df.index:
        row_parts = [latex_escape(str(row_label))]
        for col in df.columns:
            val = df.loc[row_label, col]
            key = f"{row_label}:{col}"
            footnote = significance_footnotes.get(key)
            is_best = (
                highlight_best
                and col in best_vals
                and pd.notna(val)
                and val == best_vals[col]
            )
            row_parts.append(_format_value(val, is_best, footnote))
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("\\bottomrule")

    # Significance footnote legend
    if significance_footnotes:
        lines.append(
            "\\multicolumn{" + str(ncols + 1) + "}{l}"
            "{\\footnotesize $^*p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$} \\\\"
        )

    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)
