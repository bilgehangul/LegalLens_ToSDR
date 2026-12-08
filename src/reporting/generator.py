"""Report generation orchestrator.

Collects experiment metrics, generates LaTeX tables and chart figures,
renders Jinja2 templates, and writes a manifest.

Exports:
    create_latex_env: Build a Jinja2 Environment with LaTeX-safe delimiters.
    ReportGenerator: Main orchestrator class.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import jinja2
import pandas as pd

from src.comparison.charts import bar_chart, heatmap_chart, radar_chart
from src.comparison.compare import compare_runs, grouped_comparison, load_runs
from src.comparison.formatters import latex_escape, to_latex


# ---------------------------------------------------------------------------
# Jinja2 environment helpers
# ---------------------------------------------------------------------------

def _format_metric(value: float, decimals: int = 3) -> str:
    """Round a metric value to *decimals* decimal places."""
    if pd.isna(value):
        return "--"
    return f"{value:.{decimals}f}"


def _format_pvalue(p: float) -> str:
    """Return significance stars for a p-value."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _format_html_cell(value: object) -> str:
    """Format a cell value for HTML output."""
    if pd.isna(value):
        return "--"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def create_latex_env(template_dir: Path) -> jinja2.Environment:
    """Create a Jinja2 Environment with custom LaTeX-safe delimiters.

    Delimiters
    ----------
    - Block:    ``\\BLOCK{...}``
    - Variable: ``\\VAR{...}``
    - Comment:  ``\\#{...}``
    """
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_dir)),
        block_start_string=r"\BLOCK{",
        block_end_string="}",
        variable_start_string=r"\VAR{",
        variable_end_string="}",
        comment_start_string=r"\#{",
        comment_end_string="}",
        line_statement_prefix=None,
        line_comment_prefix=None,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )
    env.filters["latex_escape"] = latex_escape
    env.filters["format_metric"] = _format_metric
    env.filters["format_pvalue"] = _format_pvalue
    return env


# ---------------------------------------------------------------------------
# ReportGenerator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """Orchestrate report generation from experiment runs.

    Parameters
    ----------
    runs_csv:
        Path to the consolidated ``runs.csv`` file.
    template:
        ``"paper"`` for LaTeX or ``"html"`` for an HTML quick-review report.
    output_dir:
        Base directory for reports.  A timestamped subdirectory is created
        automatically (``reports/{report_id}/``).
    """

    def __init__(
        self,
        runs_csv: Path,
        template: str = "paper",
        output_dir: Path | None = None,
    ) -> None:
        self.runs_csv = Path(runs_csv)
        self.template = template
        self.report_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if output_dir is None:
            output_dir = Path("reports")
        self.output_dir = Path(output_dir) / self.report_id
        self._template_dir = Path(__file__).parent / "templates"

    # -- public API ---------------------------------------------------------

    def generate(
        self,
        run_ids: list[str],
        group_by: list[str] | None = None,
        metrics: list[str] | None = None,
    ) -> Path:
        """Generate a full report and return the output directory path."""
        # Prepare output structure
        tables_dir = self.output_dir / "tables"
        figures_dir = self.output_dir / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        runs_df = load_runs(self.runs_csv, run_ids=run_ids)
        comparison_df = compare_runs(runs_df, metrics=metrics)

        # Generate artifacts
        tables_meta = self._generate_tables(runs_df, comparison_df, tables_dir, group_by, metrics)
        figures_meta = self._generate_figures(comparison_df, figures_dir, metrics)

        # Build run details for HTML
        run_details = []
        for _, row in runs_df.iterrows():
            run_details.append(row.to_dict())

        # Render template
        report_content = self._render_template(
            tables=tables_meta,
            figures=figures_meta,
            comparison_df=comparison_df,
            run_details=run_details,
            run_ids=run_ids,
        )

        # Write report file
        if self.template == "paper":
            report_file = self.output_dir / "report.tex"
        else:
            report_file = self.output_dir / "report.html"
        report_file.write_text(report_content, encoding="utf-8")

        # Write manifest
        generated_files = (
            [f"tables/{t['filename']}" for t in tables_meta]
            + [f"figures/{f['filename']}" for f in figures_meta]
            + [report_file.name]
        )
        manifest = {
            "report_id": self.report_id,
            "template": self.template,
            "run_ids": run_ids,
            "generated_files": generated_files,
            "date": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = self.output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return self.output_dir

    # -- private helpers ----------------------------------------------------

    def _generate_tables(
        self,
        runs_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        tables_dir: Path,
        group_by: list[str] | None,
        metrics: list[str] | None,
    ) -> list[dict]:
        """Generate LaTeX table files and return metadata dicts."""
        tables_meta: list[dict] = []

        # Main comparison table
        latex_str = to_latex(
            comparison_df,
            caption="Run Comparison",
            label="tab:run-comparison",
        )
        fname = "comparison.tex"
        (tables_dir / fname).write_text(latex_str, encoding="utf-8")
        tables_meta.append({
            "filename": fname,
            "caption": "Run Comparison",
            "label": "tab:run-comparison",
        })

        # Grouped tables
        if group_by:
            for gvar in group_by:
                if gvar in runs_df.columns:
                    grouped_df = grouped_comparison(runs_df, gvar, metrics=metrics)
                    # Flatten multi-level columns for to_latex
                    flat_df = grouped_df.copy()
                    flat_df.columns = [f"{m}_{s}" for m, s in flat_df.columns]
                    glatex = to_latex(
                        flat_df,
                        caption=f"Comparison grouped by {gvar}",
                        label=f"tab:grouped-{gvar}",
                    )
                    gfname = f"grouped_{gvar}.tex"
                    (tables_dir / gfname).write_text(glatex, encoding="utf-8")
                    tables_meta.append({
                        "filename": gfname,
                        "caption": f"Comparison grouped by {gvar}",
                        "label": f"tab:grouped-{gvar}",
                    })

        return tables_meta

    def _generate_figures(
        self,
        comparison_df: pd.DataFrame,
        figures_dir: Path,
        metrics: list[str] | None,
    ) -> list[dict]:
        """Generate chart PNG files and return metadata dicts."""
        figures_meta: list[dict] = []
        metric_cols = list(comparison_df.columns) if metrics is None else metrics

        # Bar chart for each metric
        for metric in metric_cols:
            if metric in comparison_df.columns:
                fname = f"bar_{metric}.png"
                bar_chart(comparison_df, metric, figures_dir / fname)
                figures_meta.append({
                    "filename": fname,
                    "caption": f"Bar chart: {metric}",
                    "label": f"fig:bar-{metric}",
                })

        # Radar chart if multiple metrics
        if len(metric_cols) >= 2:
            valid_metrics = [m for m in metric_cols if m in comparison_df.columns]
            if len(valid_metrics) >= 2:
                fname = "radar_all.png"
                radar_chart(comparison_df, valid_metrics, figures_dir / fname)
                figures_meta.append({
                    "filename": fname,
                    "caption": "Radar chart: all metrics",
                    "label": "fig:radar-all",
                })

        # Heatmap
        if len(metric_cols) >= 2 and len(comparison_df) >= 2:
            fname = "heatmap.png"
            heatmap_chart(comparison_df, figures_dir / fname)
            figures_meta.append({
                "filename": fname,
                "caption": "Metric heatmap across runs",
                "label": "fig:heatmap",
            })

        return figures_meta

    def _render_template(
        self,
        tables: list[dict],
        figures: list[dict],
        comparison_df: pd.DataFrame,
        run_details: list[dict],
        run_ids: list[str],
    ) -> str:
        """Render the selected Jinja2 template with report data."""
        context = {
            "report_id": self.report_id,
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "run_ids": run_ids,
            "tables": tables,
            "figures": figures,
            "metrics_table": comparison_df,
            "run_details": run_details,
            "dataset_stats": {},
            "run_summaries": [],
            "run_summary_headers": [],
        }

        if self.template == "paper":
            env = create_latex_env(self._template_dir)
            tmpl = env.get_template("paper.tex.j2")
        else:
            env = jinja2.Environment(
                loader=jinja2.FileSystemLoader(str(self._template_dir)),
                autoescape=False,
            )
            env.filters["format_cell"] = _format_html_cell
            tmpl = env.get_template("report.html.j2")

        return tmpl.render(**context)
