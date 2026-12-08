"""Comparison engine, output formatters, and chart generators.

Submodules:
    compare: Side-by-side and grouped comparison engine.
    formatters: CSV, Markdown, and LaTeX table export.
    charts: Bar, radar, confusion matrix, heatmap, and distribution charts.
"""

from src.comparison.charts import (
    bar_chart,
    confusion_matrix_chart,
    distribution_chart,
    heatmap_chart,
    radar_chart,
)
from src.comparison.compare import (
    best_per_group,
    compare_runs,
    grouped_comparison,
    load_runs,
)
from src.comparison.formatters import (
    latex_escape,
    to_csv,
    to_latex,
    to_markdown,
)

__all__ = [
    "bar_chart",
    "best_per_group",
    "compare_runs",
    "confusion_matrix_chart",
    "distribution_chart",
    "grouped_comparison",
    "heatmap_chart",
    "latex_escape",
    "load_runs",
    "radar_chart",
    "to_csv",
    "to_latex",
    "to_markdown",
]
