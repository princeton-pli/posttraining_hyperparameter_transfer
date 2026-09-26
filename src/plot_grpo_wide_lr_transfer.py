#!/usr/bin/env python
"""Plot independent task/parameterization LR sweeps from results_wide.csv.

Run from any directory:
    python src/plot_grpo_wide_lr_transfer.py

Style reference: Figures 2–3 of https://arxiv.org/pdf/2505.01618.
Only the supplied CSV supplies observations; no run logs are reprocessed.
"""

import argparse
import csv
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullLocator


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "results/grpo_all_tasks/results_wide.csv"
TASKS = {
    "gsm8k": ("GSM8k-Aug", "answer exact match"),
    "if": ("Instruction following", "constraints satisfied"),
    "kodcode": ("KodCode", "unit-test pass rate"),
    "numina": ("NuminaMath-CoT", "boxed answer match"),
    "wikisql": ("WikiSQL", "SQL exact match"),
}
PARAMETERIZATIONS = {"completep": "properly scaled", "baseline": "baseline"}
SERIES_STYLES = {
    "": {"marker": "o", "linestyle": "-"},
    "1000 steps": {"marker": "o", "linestyle": "-"},
    "1500 steps": {"marker": "s", "linestyle": (0, (4, 2))},
}
PAPER_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "0.72",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.15,
    "lines.markersize": 3.2,
    "lines.markeredgewidth": 0.4,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "0.88",
    "legend.fancybox": False,
    "legend.borderpad": 0.45,
    "legend.labelspacing": 0.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
}


def parse_lr(label):
    value = 2.0 ** int(label[2:]) if label.startswith("2^") else float(label)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid learning-rate column: {label!r}")
    return value


def read_sweeps(path):
    """Keep rows as independent curves and preserve every nonempty value."""
    sweeps = []
    seen = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        metadata = {"task", "parameterization", "hidden_size", "series"}
        if not metadata.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain {sorted(metadata)}")
        lr_columns = [(column, parse_lr(column)) for column in reader.fieldnames
                      if column not in metadata]
        if len({lr for _, lr in lr_columns}) != len(lr_columns):
            raise ValueError("CSV contains duplicate numerical learning rates")
        for row in reader:
            task, param = row["task"], row["parameterization"]
            width, series = int(row["hidden_size"]), row["series"].strip()
            if task not in TASKS or param not in PARAMETERIZATIONS:
                raise ValueError(f"Unknown task or parameterization: {task}, {param}")
            if series not in SERIES_STYLES:
                raise ValueError(f"Unknown training series: {series!r}")
            key = (task, param, width, series)
            if key in seen:
                raise ValueError(f"Duplicate sweep: {key}")
            seen.add(key)
            points = sorted((lr, float(row[column])) for column, lr in lr_columns
                            if row[column] and row[column].strip())
            if any(not math.isfinite(reward) or not 0 <= reward <= 1
                   for _, reward in points):
                raise ValueError(f"Invalid evaluation reward in {key}")
            if points:
                sweeps.append({"task": task, "parameterization": param,
                               "width": width, "series": series, "points": points})
    if not sweeps:
        raise ValueError("CSV contains no observations")
    return sweeps


def task_limits(sweeps):
    """Use identical x and y limits for both parameterizations of a task."""
    points = [point for sweep in sweeps for point in sweep["points"]]
    min_exponent = math.floor(math.log2(min(lr for lr, _ in points)))
    max_exponent = math.ceil(math.log2(max(lr for lr, _ in points)))
    # Label every other power for wide sweeps, keeping plots readable at column size.
    stride = 2 if max_exponent - min_exponent > 6 else 1
    exponents = list(range(min_exponent, max_exponent + 1, stride))
    if exponents[-1] != max_exponent:
        exponents.append(max_exponent)
    ymax = max(reward for _, reward in points)
    ymax = max(0.05, ymax * 1.12)
    return {
        "xlim": (2.0 ** (min_exponent - 0.18), 2.0 ** (max_exponent + 0.18)),
        "ylim": (-ymax * 0.025, ymax),
        "xticks": [2.0 ** exponent for exponent in exponents],
    }


def draw_plot(task, param, sweeps, limits, colors):
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.18, top=0.87)
    for sweep in sorted(sweeps, key=lambda item: (item["series"], item["width"])):
        x, y = zip(*sweep["points"])
        ax.plot(x, y, color=colors[sweep["width"]],
                **SERIES_STYLES[sweep["series"]],
                markerfacecolor="white" if sweep["series"] == "1500 steps"
                else colors[sweep["width"]])

    ax.set_xscale("log", base=2)
    ax.set_xlim(limits["xlim"])
    ax.set_ylim(limits["ylim"])
    ax.xaxis.set_major_locator(FixedLocator(limits["xticks"]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=2))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=5,
                                         steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(r"GRPO learning rate $\eta$")
    ax.set_ylabel("Evaluation reward")
    ax.set_title(f"{TASKS[task][0]} · {PARAMETERIZATIONS[param]}", pad=9)

    width_handles = [Line2D([], [], color=colors[width], marker="o", label=str(width))
                     for width in sorted({sweep["width"] for sweep in sweeps})]
    width_legend = ax.legend(handles=width_handles, title="Width", loc="lower left")
    series = sorted({sweep["series"] for sweep in sweeps})
    if any(series):
        ax.add_artist(width_legend)
        series_handles = [Line2D([], [], color="0.35", label=name.replace("1000", "1,000")
                                .replace("1500", "1,500"),
                                markerfacecolor="white" if name == "1500 steps" else "0.35",
                                **SERIES_STYLES[name]) for name in series]
        ax.legend(handles=series_handles, title="Training schedule", loc="lower center")
    return fig


def write_readme(path, source, entries, count):
    lines = [
        "# GRPO learning-rate transfer curves", "",
        f"Source: `{source.name}`. All {count} nonempty CSV values are plotted.", "",
        "Each task and parameterization has an independent PDF, SVG, and 300-dpi PNG.",
        f"The multipage PDF contains those same {len(entries)} independent figures.", "",
        "Figures use thin lines, small markers, a viridis width palette, light grids,",
        "and powers-of-two ticks, following the transfer plots in Figures 2–3 of the",
        "[formatting reference](https://arxiv.org/pdf/2505.01618).", "",
        "## Data handling", "",
        "- The source parameterization key `completep` is displayed as **properly scaled**.",
        "- Colors identify hidden widths consistently across all figures.",
        "- Both parameterizations of a task use identical axis limits.",
        "- Every recorded reward is preserved, including zeros and non-power-of-two learning rates.",
        "- Empty cells are omitted, not interpreted as zero. Lines connect measured points",
        "  within each sweep; no smoothing, extrapolation, or fitted optimum is added.",
        "- Rows with different training schedules remain separate curves. When present,",
        "  1,000-step runs use solid lines/circles and 1,500-step runs use dashed",
        "  lines/open squares.",
        "- The vertical axis shows the reward values supplied in the CSV. The exporter",
        "  defaults to the mean of the last two evaluation rewards; the wide CSV itself",
        "  does not encode which reward statistic was selected at export time.", "",
        "## Files", "",
        "[All figures, one per page (PDF)](learning_rate_transfer_all.pdf)", "",
        "| Task | Parameterization | PDF | SVG | PNG |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task, param, stem in entries:
        lines.append(f"| {TASKS[task][0]} | {PARAMETERIZATIONS[param]} | "
                     f"[PDF]({stem}.pdf) | [SVG]({stem}.svg) | [PNG]({stem}.png) |")
    lines += ["", "## Task rewards", "", "| Task | Reward |", "| --- | --- |"]
    lines += [f"| {title} | {metric} |" for title, metric in TASKS.values()]
    lines += ["", "## Reproduce", "", "From the repository root:", "", "```bash",
              "python src/plot_grpo_wide_lr_transfer.py", "```", "",
              "Dependencies: Python and Matplotlib. Use `--input` and `--output-dir`",
              "to select a different CSV or destination. From the extracted ZIP:", "",
              "```bash", "python src/plot_grpo_wide_lr_transfer.py \\",
              "  --input source/results_wide.csv --output-dir plots", "```", ""]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_INPUT.parent / "lr_transfer_plots")
    args = parser.parse_args()
    sweeps = read_sweeps(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    widths = sorted({sweep["width"] for sweep in sweeps})
    colors = {width: plt.get_cmap("viridis")(0.06 + 0.79 * i / max(1, len(widths) - 1))
              for i, width in enumerate(widths)}
    entries, files = [], []
    combined = args.output_dir / "learning_rate_transfer_all.pdf"
    with plt.rc_context(PAPER_STYLE), PdfPages(combined) as pdf:
        pdf.infodict()["Title"] = "GRPO learning-rate transfer: properly scaled and baseline"
        for task in TASKS:
            task_sweeps = [sweep for sweep in sweeps if sweep["task"] == task]
            if not task_sweeps:
                continue
            limits = task_limits(task_sweeps)
            for param, label in PARAMETERIZATIONS.items():
                selected = [sweep for sweep in task_sweeps if sweep["parameterization"] == param]
                if not selected:
                    continue
                fig = draw_plot(task, param, selected, limits, colors)
                stem = f"{task}_{label.replace(' ', '_')}"
                for extension in ("pdf", "svg", "png"):
                    output = args.output_dir / f"{stem}.{extension}"
                    fig.savefig(output, dpi=300)
                    files.append(output)
                pdf.savefig(fig)
                plt.close(fig)
                entries.append((task, param, stem))
    count = sum(len(sweep["points"]) for sweep in sweeps)
    readme = args.output_dir / "README.md"
    write_readme(readme, args.input, entries, count)
    archive_path = args.output_dir / "learning_rate_transfer_plots.zip"
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for path in files + [combined, readme]:
            archive.write(path, path.name)
        archive.write(args.input, "source/results_wide.csv")
        archive.write(Path(__file__), "src/plot_grpo_wide_lr_transfer.py")
    print(f"Plotted {count} observations in {len(sweeps)} curves across {len(entries)} figures.")
    print(f"Saved PDF, SVG, and PNG files to {args.output_dir}")
    print(f"Combined PDF: {combined}")
    print(f"Download archive: {archive_path}")


if __name__ == "__main__":
    main()
