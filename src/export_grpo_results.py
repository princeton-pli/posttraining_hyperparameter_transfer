#!/usr/bin/env python
"""Consolidate every GRPO learning-rate sweep into one set of tables.

Reads the run-name registry that drives the transfer figures, so the export
cannot drift away from what is plotted.

Writes to results/grpo_all_tasks/:
    results_long.csv  one row per (task, parameterization, width, series, lr)
    results_wide.csv  the same rewards pivoted with one column per lr
    best_lr.csv       argmax lr per sweep, on the full grid and on the
                      power-of-two sub-grid shared by every width

Usage:
    python src/export_grpo_results.py
    python src/export_grpo_results.py --metric best_eval_reward
"""

import argparse
import csv
import math
from pathlib import Path

from plot_grpo_task_lr_transfer import (
    COLLAPSE_THRESHOLD,
    REPO_ROOT,
    TASKS,
    load_reward_curve,
    resolve_lrs,
    series_templates,
)

OUT_DIR = REPO_ROOT / "results" / "grpo_all_tasks"
METRICS = ("late_eval_reward", "final_eval_reward", "best_eval_reward")

LONG_COLUMNS = ["task", "task_title", "parameterization", "hidden_size", "series",
                "grpo_lr", "lr_label", "status", "late_eval_reward", "final_eval_reward",
                "best_eval_reward", "best_step", "last_step", "n_evals", "reward_metric", "run"]


def lr_label(value):
    exponent = math.log2(value)
    return f"2^{round(exponent)}" if abs(exponent - round(exponent)) < 1e-9 else f"{value:g}"


def is_power_of_two(value):
    exponent = math.log2(value)
    return abs(exponent - round(exponent)) < 1e-9


def collect():
    records = []
    for name, task in TASKS.items():
        for parameterization, by_width in task["runs"].items():
            for width, entry in by_width.items():
                for series, template in series_templates(entry).items():
                    for lr in resolve_lrs(task, parameterization, series):
                        run = template.format(lr=lr)
                        curve = load_reward_curve(run)
                        row = {
                            "task": name,
                            "task_title": task["title"],
                            "reward_metric": task["reward_label"],
                            "parameterization": parameterization,
                            "hidden_size": width,
                            "series": series,
                            "grpo_lr": float(lr),
                            "lr_label": lr_label(float(lr)),
                            "run": run,
                        }
                        if curve is None:
                            records.append({**row, "status": "not_run"})
                            continue
                        collapsed = curve["late_eval_reward"] < COLLAPSE_THRESHOLD
                        records.append({
                            **row,
                            "status": "collapsed" if collapsed else "ok",
                            "last_step": curve["steps"][-1],
                            **{k: curve[k] for k in METRICS},
                            "best_step": curve["best_step"],
                            "n_evals": curve["n_evals"],
                        })
    return records


def sweep_key(record):
    return (record["task"], record["parameterization"], record["hidden_size"], record["series"])


def write_long(records, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LONG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r["task"], r["parameterization"],
                                                r["hidden_size"], r["series"], r["grpo_lr"])):
            writer.writerow(r)
    print(f"saved {path}")


def write_wide(records, metric, path):
    grid = sorted({r["grpo_lr"] for r in records})
    columns = ["task", "parameterization", "hidden_size", "series"] + [lr_label(v) for v in grid]
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for key in sorted({sweep_key(r) for r in records}):
            rows = {r["grpo_lr"]: r for r in records if sweep_key(r) == key}
            cells = []
            for lr in grid:
                r = rows.get(lr)
                cells.append("" if r is None or r["status"] == "not_run"
                             else f"{r[metric]:.4f}")
            writer.writerow(list(key) + cells)
    print(f"saved {path}")


def shared_power_of_two_grid(records, task, parameterization):
    """Power-of-two lrs that every width in this sweep actually ran."""
    sweeps = [r for r in records if r["task"] == task
              and r["parameterization"] == parameterization
              and r["status"] != "not_run" and is_power_of_two(r["grpo_lr"])]
    widths = {r["hidden_size"] for r in sweeps}
    if not widths:
        return set()
    return set.intersection(*[{r["grpo_lr"] for r in sweeps if r["hidden_size"] == w}
                              for w in widths])


def write_best_lr(records, metric, path):
    columns = ["task", "parameterization", "hidden_size", "series", "n_lrs_run",
               "best_lr", "best_lr_label", f"best_{metric}",
               "best_lr_shared_grid", "best_lr_shared_grid_label", f"shared_grid_{metric}",
               "collapse_onset_lr_label"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for key in sorted({sweep_key(r) for r in records}):
            task, parameterization, width, series = key
            rows = [r for r in records if sweep_key(r) == key and r["status"] != "not_run"]
            healthy = [r for r in rows if r["status"] == "ok"]
            if not healthy:
                continue
            best = max(healthy, key=lambda r: r[metric])
            shared = shared_power_of_two_grid(records, task, parameterization)
            in_shared = [r for r in healthy if r["grpo_lr"] in shared]
            best_shared = max(in_shared, key=lambda r: r[metric]) if in_shared else None
            collapsed = sorted((r for r in rows if r["status"] == "collapsed"),
                               key=lambda r: r["grpo_lr"])
            writer.writerow({
                "task": task,
                "parameterization": parameterization,
                "hidden_size": width,
                "series": series,
                "n_lrs_run": len(rows),
                "best_lr": best["grpo_lr"],
                "best_lr_label": best["lr_label"],
                f"best_{metric}": f"{best[metric]:.4f}",
                "best_lr_shared_grid": best_shared["grpo_lr"] if best_shared else "",
                "best_lr_shared_grid_label": best_shared["lr_label"] if best_shared else "",
                f"shared_grid_{metric}": f"{best_shared[metric]:.4f}" if best_shared else "",
                "collapse_onset_lr_label": collapsed[0]["lr_label"] if collapsed else "",
            })
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=METRICS, default="late_eval_reward",
                        help="reward statistic used for the wide and best-lr tables")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = collect()
    ran = [r for r in records if r["status"] != "not_run"]
    print(f"{len(ran)} runs with eval rewards, {len(records) - len(ran)} grid points not run")

    write_long(records, OUT_DIR / "results_long.csv")
    write_wide(ran, args.metric, OUT_DIR / "results_wide.csv")
    write_best_lr(records, args.metric, OUT_DIR / "best_lr.csv")


if __name__ == "__main__":
    main()
