#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


METRIC_SPECS = (
    ("best_val_loss", "Best validation loss", "best_val_loss_vs_eta0.png"),
    ("final_val_loss", "Final validation loss", "final_val_loss_vs_eta0.png"),
    ("final_train_loss", "Final training loss", "final_train_loss_vs_eta0.png"),
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot hyperparameter-transfer summaries.")
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--divergence-plot-multiplier", type=float, default=1.05)
    return parser.parse_args()


def coerce_diverged(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    lowered = series.fillna(False).astype(str).str.lower()
    return lowered.isin({"1", "true", "yes"})


def config_label(row: pd.Series) -> str:
    sweep = str(row.get("sweep", "width"))
    hidden_size = int(row["hidden_size"])
    depth = int(row["depth"])
    if sweep == "width":
        return f"width={hidden_size}"
    if sweep == "depth":
        return f"depth={depth}"
    return f"width={hidden_size}, depth={depth}"


def add_plot_values(df: pd.DataFrame, metric: str, divergence_plot_multiplier: float) -> pd.DataFrame:
    data = df.copy()
    diverged = coerce_diverged(data["diverged"])
    metric_values = pd.to_numeric(data[metric], errors="coerce")

    if metric.endswith("val_loss"):
        fallback_values = pd.to_numeric(data.get("last_finite_val_loss", np.nan), errors="coerce")
    else:
        fallback_values = pd.to_numeric(data.get("last_finite_train_loss", np.nan), errors="coerce")

    finite_pool = np.concatenate(
        [
            metric_values[np.isfinite(metric_values)].to_numpy(dtype=float),
            fallback_values[np.isfinite(fallback_values)].to_numpy(dtype=float),
        ]
    )
    max_finite = float(np.max(finite_pool)) if finite_pool.size else 1.0
    if not np.isfinite(max_finite) or max_finite <= 0:
        max_finite = 1.0
    fallback_y = max_finite * divergence_plot_multiplier

    plot_values = []
    for metric_value, fallback_value, is_diverged in zip(metric_values, fallback_values, diverged, strict=False):
        if np.isfinite(metric_value):
            plot_values.append(float(metric_value))
        elif is_diverged and np.isfinite(fallback_value):
            plot_values.append(float(fallback_value))
        elif is_diverged:
            plot_values.append(float(fallback_y))
        else:
            plot_values.append(float("nan"))

    data["diverged"] = diverged
    data["plot_value"] = plot_values
    return data


def save_plot(fig: plt.Figure, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_metric(
    summary_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_path: Path,
    divergence_plot_multiplier: float,
):
    data = add_plot_values(summary_df, metric, divergence_plot_multiplier)
    data = data.sort_values(["hidden_size", "depth", "eta0"])

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plotted_any = False

    for idx, (_, group) in enumerate(data.groupby(["hidden_size", "depth"], sort=True)):
        group = group.sort_values("eta0")
        label = config_label(group.iloc[0])
        color = colors[idx % len(colors)]
        eta = group["eta0"].to_numpy(dtype=float)
        y = group["plot_value"].to_numpy(dtype=float)
        valid = np.isfinite(eta) & np.isfinite(y)
        finite_mask = valid & (~group["diverged"].to_numpy(dtype=bool))
        diverged_mask = valid & group["diverged"].to_numpy(dtype=bool)

        if finite_mask.any():
            ax.plot(
                eta[finite_mask],
                y[finite_mask],
                marker="o",
                linewidth=1.5,
                color=color,
                label=label,
            )
            plotted_any = True
        else:
            ax.plot([], [], color=color, label=label)

        if diverged_mask.any():
            ax.scatter(
                eta[diverged_mask],
                y[diverged_mask],
                marker="x",
                s=70,
                linewidths=2.0,
                color=color,
            )
            plotted_any = True

    ax.set_xscale("log")
    ax.set_xlabel("base learning rate eta0")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.25)

    sweep_values = summary_df["sweep"].dropna().unique().tolist()
    sweep_label = str(sweep_values[0]) if sweep_values else "transfer"
    ax.set_title(f"{sweep_label} sweep: {ylabel.lower()}")

    if plotted_any:
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], marker="x", linestyle="None", color="black", markersize=8, label="x = diverged"))
        labels.append("x = diverged")
        ax.legend(handles, labels, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No plottable data", ha="center", va="center", transform=ax.transAxes)

    save_plot(fig, output_path)


def plot_summary(summary_df: pd.DataFrame, output_dir: Path, divergence_plot_multiplier: float):
    for sweep, sweep_df in summary_df.groupby("sweep", sort=False):
        for metric, ylabel, filename in METRIC_SPECS:
            output_path = output_dir / str(sweep) / filename
            plot_metric(
                summary_df=sweep_df,
                metric=metric,
                ylabel=ylabel,
                output_path=output_path,
                divergence_plot_multiplier=divergence_plot_multiplier,
            )


def main():
    args = parse_args()
    summary_df = pd.read_csv(args.summary_csv)
    plot_summary(
        summary_df=summary_df,
        output_dir=args.output_dir,
        divergence_plot_multiplier=args.divergence_plot_multiplier,
    )


if __name__ == "__main__":
    main()
