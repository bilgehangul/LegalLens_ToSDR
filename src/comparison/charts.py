"""Chart generators for experiment comparison.

All chart functions save to *output_path* (supports .png, .pdf, .pgf),
close the figure after saving to prevent memory leaks, and return the
output path.

Functions:
    bar_chart: Grouped bar chart comparing runs/groups on a metric.
    radar_chart: Spider/radar plot for multiple metrics per run.
    confusion_matrix_chart: Confusion matrix via sklearn.
    heatmap_chart: Seaborn heatmap of metrics across runs/groups.
    distribution_chart: Histogram of a value distribution.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd


def _setup_backend(output_path: Path) -> None:
    """Set matplotlib backend based on output format.

    Note: ``matplotlib.use()`` has no effect if ``matplotlib.pyplot`` has
    already been imported in this process.  This is a known matplotlib
    constraint.  For reliable backend selection, ensure this function is
    called before any ``import matplotlib.pyplot`` statement.
    """
    suffix = Path(output_path).suffix.lower()
    if suffix == ".pgf":
        matplotlib.use("pgf")
    else:
        matplotlib.use("Agg")


def bar_chart(
    df: pd.DataFrame,
    metric: str,
    output_path: Path,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 6),
) -> Path:
    """Grouped bar chart comparing runs/groups on *metric*."""
    _setup_backend(output_path)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    labels = [str(idx) for idx in df.index]
    values = df[metric].values
    x = np.arange(len(labels))
    ax.bar(x, values, color="steelblue", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title or f"Comparison: {metric}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return Path(output_path)


def radar_chart(
    df: pd.DataFrame,
    metrics: list[str],
    output_path: Path,
    title: str | None = None,
    figsize: tuple[int, int] = (8, 8),
) -> Path:
    """Spider/radar plot showing multiple metrics per run/group.

    Metrics are normalized to 0-1 for comparability.
    """
    _setup_backend(output_path)
    import matplotlib.pyplot as plt

    # Normalize metrics to 0-1
    data = df[metrics].copy()
    for col in metrics:
        col_min, col_max = data[col].min(), data[col].max()
        if col_max > col_min:
            data[col] = (data[col] - col_min) / (col_max - col_min)
        else:
            data[col] = 1.0

    num_vars = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    for idx in data.index:
        values = data.loc[idx].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=str(idx))
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, size=8)
    ax.set_title(title or "Metric Comparison", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return Path(output_path)


def confusion_matrix_chart(
    y_true: list,
    y_pred: list,
    labels: list,
    output_path: Path,
    title: str | None = None,
    normalize: bool = True,
) -> Path:
    """Confusion matrix using sklearn ConfusionMatrixDisplay."""
    _setup_backend(output_path)
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    norm = "true" if normalize else None
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=norm)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(title or "Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return Path(output_path)


def heatmap_chart(
    df: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    figsize: tuple[int, int] = (12, 8),
    cmap: str = "YlOrRd",
) -> Path:
    """Seaborn heatmap of metrics across runs/groups."""
    _setup_backend(output_path)
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(df, annot=True, fmt=".3f", cmap=cmap, ax=ax, linewidths=0.5)
    ax.set_title(title or "Metric Heatmap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return Path(output_path)


def distribution_chart(
    values: list[float],
    output_path: Path,
    title: str | None = None,
    xlabel: str | None = None,
    bins: int = 20,
) -> Path:
    """Histogram of a value distribution."""
    _setup_backend(output_path)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=bins, color="steelblue", edgecolor="black", linewidth=0.5)
    ax.set_xlabel(xlabel or "Value")
    ax.set_ylabel("Count")
    ax.set_title(title or "Distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return Path(output_path)
