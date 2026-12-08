"""Report generation: LaTeX and HTML templates, orchestrator, and CLI.

Submodules:
    generator: ReportGenerator orchestrates metrics collection, table/figure
               generation, and template rendering.
"""

from src.reporting.generator import ReportGenerator, create_latex_env

__all__ = ["ReportGenerator", "create_latex_env"]
