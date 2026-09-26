#!/usr/bin/env python
"""How much does the GRPO learning-rate optimum transfer across width, per task?

For every task x parameterization x width sweep registered in
plot_grpo_task_lr_transfer.py this script rebuilds the lr -> reward curve from
trainer_state.json and measures

  * the optimum lr: argmax on the power-of-two grid shared by all widths, and a
    continuous estimate from a least-squares parabola in log2(lr) fitted to the
    healthy points within +-1.25 octaves of the argmax, with a parametric
    bootstrap (binomial eval noise) for its uncertainty;
  * the basin: octave span over which reward stays within 95% (and 90%) of the
    peak, and the collapse edge (smallest lr whose late reward < 0.05);
  * task-difficulty descriptors from the same logs: completion length, reward,
    fraction of zero-variance groups and entropy of the near-SFT policy (first
    logging window of the smallest-lr run), plus the same at the optimum.

Transfer per task x parameterization is then summarised as the octave shift of
the optimum from width 512 to 1024 and 2048 (discrete and continuous), the
slope of log2(optimum) against log2(width), a whole-curve alignment shift, the
regret from reusing the 512 optimum at a larger width, and the collapse-edge
shift. Spearman correlations against the difficulty descriptors close the loop.

Writes CSVs, a markdown summary and figures to results/grpo_all_tasks/task_transfer/.

Usage:
    python src/analyze_grpo_task_transfer.py            # analysis + figures
    python src/analyze_grpo_task_transfer.py --no-plots
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grpo_task_lr_transfer import (  # noqa: E402
    COLLAPSE_THRESHOLD, OUTPUTS, REPO_ROOT, TASKS, find_trainer_state, resolve_lrs, series_templates,
)

OUT_DIR = REPO_ROOT / "results" / "grpo_all_tasks" / "task_transfer"
PARAMS = ("completep", "baseline")
PARAM_LABEL = {"completep": "CompleteP", "baseline": "baseline (SP)"}
REF_WIDTH = 512
# Ordered by completion length of the SFT policy (short -> long), see sweep_metrics.csv.
TASK_ORDER = ["wikisql", "gsm8k", "kodcode", "if", "numina"]
TASK_TITLE = {"wikisql": "WikiSQL", "gsm8k": "GSM8k-Aug", "kodcode": "KodCode",
              "if": "Instr. following", "numina": "NuminaMath"}
FIT_HALF_WINDOW = 1.25   # octaves around the argmax used for the parabola
PEAK_CLIP = 1.0          # continuous peak may not leave +-1 octave of the argmax
N_BOOT = 4000
RNG = np.random.default_rng(0)
NAN = float("nan")


# --------------------------------------------------------------------------- loading
def _mean(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else NAN


def _late_mean(rows, key, n=2):
    return _mean([r.get(key) for r in rows[-n:]])


def load_run(run_name):
    run_dir = OUTPUTS / run_name
    if not run_dir.is_dir():
        return None
    state = find_trainer_state(run_dir)
    if state is None:
        return None
    history = json.loads(state.read_text())["log_history"]
    evals = sorted((e for e in history if "eval_reward" in e), key=lambda e: e["step"])
    trains = sorted((e for e in history if "reward" in e and "eval_reward" not in e),
                    key=lambda e: e["step"])
    if not evals or not trains:
        return None
    first = trains[0]
    n_eval = round(evals[0]["eval_runtime"] * evals[0]["eval_samples_per_second"])
    return {
        "n_evals": len(evals),
        "last_step": evals[-1]["step"],
        "n_eval_prompts": n_eval,
        "late_eval_reward": _late_mean(evals, "eval_reward"),
        "final_eval_reward": evals[-1]["eval_reward"],
        "best_eval_reward": max(e["eval_reward"] for e in evals),
        "first_eval_reward": evals[0]["eval_reward"],
        "first_eval_len": evals[0].get("eval_completions/mean_length", NAN),
        "late_eval_len": _late_mean(evals, "eval_completions/mean_length"),
        "late_eval_clipped": _late_mean(evals, "eval_completions/clipped_ratio"),
        "late_eval_zero_std": _late_mean(evals, "eval_frac_reward_zero_std"),
        "late_eval_entropy": _late_mean(evals, "eval_entropy"),
        "first_train_step": first["step"],
        "first_train_reward": first["reward"],
        "first_train_reward_std": first.get("reward_std", NAN),
        "first_train_len": first["completions/mean_length"],
        "first_train_clipped": first.get("completions/clipped_ratio", NAN),
        "first_train_zero_std": first.get("frac_reward_zero_std", NAN),
        "first_train_entropy": first.get("entropy", NAN),
        "late_train_reward": _late_mean(trains, "reward", 3),
        "late_train_len": _late_mean(trains, "completions/mean_length", 3),
        "late_train_zero_std": _late_mean(trains, "frac_reward_zero_std", 3),
        "late_train_entropy": _late_mean(trains, "entropy", 3),
        "eval_curve": [(e["step"], e["eval_reward"]) for e in evals],
    }


def main_series(entry, task, parameterization):
    """The series with the most learning rates (drops e.g. the 2-point IF 1500-step rerun)."""
    series = series_templates(entry)
    return max(series.items(), key=lambda kv: len(resolve_lrs(task, parameterization, kv[0])))


def is_pow2(lr):
    e = math.log2(lr)
    return abs(e - round(e)) < 1e-9


def lr_label(lr):
    return f"2^{round(math.log2(lr))}" if is_pow2(lr) else f"{lr:g}"


def collect_runs():
    runs = []
    for task_name, task in TASKS.items():
        for parameterization in PARAMS:
            for width, entry in task["runs"][parameterization].items():
                series, template = main_series(entry, task, parameterization)
                for lr_str in resolve_lrs(task, parameterization, series):
                    run_name = template.format(lr=lr_str)
                    metrics = load_run(run_name)
                    if metrics is None:
                        continue
                    lr = float(lr_str)
                    r = metrics["late_eval_reward"]
                    runs.append({
                        "task": task_name, "parameterization": parameterization, "hidden_size": width,
                        "series": series, "lr": lr, "lr_label": lr_label(lr), "x": math.log2(lr),
                        "r": r, "collapsed": r < COLLAPSE_THRESHOLD,
                        # binomial noise over eval prompts; conservative (ignores the 8
                        # generations per prompt and the 2-eval average)
                        "se": math.sqrt(max(r * (1 - r), 1e-4) / metrics["n_eval_prompts"]),
                        "run": run_name, **metrics,
                    })
    return runs


# --------------------------------------------------------------------------- per sweep
def interp(pts, x):
    """Piecewise-linear reward at log2 lr x over all points (collapsed included)."""
    xs = np.array([p["x"] for p in pts])
    ys = np.array([p["r"] for p in pts])
    return float(np.interp(x, xs, ys))


def fit_peak(xs, ys, lo, hi, fallback):
    a, b, _ = np.polyfit(xs, ys, 2)
    if a >= 0:          # not concave within the window: keep the argmax
        return fallback
    return float(min(max(-b / (2 * a), lo), hi))


def parabola_sharpness(xs, ys, r_peak):
    """Relative curvature -a/r_peak (fraction of peak lost per octave^2) and the
    implied full width of the 95%-of-peak basin, both grid independent."""
    a = np.polyfit(xs, ys, 2)[0]
    if a >= 0:
        return NAN, NAN
    curv = -a / r_peak
    return float(curv), float(2 * math.sqrt(0.05 / curv))


def basin(pts, i_best, frac):
    """Octave span around the argmax over which reward >= frac * peak."""
    thr = frac * pts[i_best]["r"]

    def cross(i, j):     # threshold crossing between points i (above) and j (below)
        xi, yi, xj, yj = pts[i]["x"], pts[i]["r"], pts[j]["x"], pts[j]["r"]
        return xi + (thr - yi) * (xj - xi) / (yj - yi)

    left, left_censored = pts[0]["x"], True
    for j in range(i_best - 1, -1, -1):
        if pts[j]["r"] < thr:
            left, left_censored = cross(j + 1, j), False
            break
    right, right_censored = pts[-1]["x"], True
    for j in range(i_best + 1, len(pts)):
        if pts[j]["r"] < thr:
            right, right_censored = cross(j - 1, j), False
            break
    return {"lo": left, "hi": right, "width": right - left,
            "censored": left_censored or right_censored}


def drop_at(pts, x0, dx, r_peak):
    """Fraction of peak reward lost dx octaves away from x0 (nan outside the grid)."""
    xs = [p["x"] for p in pts]
    if x0 + dx < xs[0] - 1e-9 or x0 + dx > xs[-1] + 1e-9:
        return NAN
    return 1 - interp(pts, x0 + dx) / r_peak


def analyze_sweep(pts):
    pts = sorted(pts, key=lambda p: p["x"])
    healthy = [p for p in pts if not p["collapsed"]]
    if len(healthy) < 2:
        return None
    best = max(healthy, key=lambda p: p["r"])
    i_best = pts.index(best)

    window = [p for p in healthy if abs(p["x"] - best["x"]) <= FIT_HALF_WINDOW]
    used_collapsed = False
    if i_best + 1 < len(pts) and pts[i_best + 1]["collapsed"]:
        # The argmax is the last healthy lr: bracket the peak with the collapsed
        # neighbour (a genuine near-zero observation), otherwise a one-sided window
        # extrapolates the vertex to the clip boundary.
        window.append(pts[i_best + 1])
        used_collapsed = True
    if len(window) < 3:
        window = sorted(pts, key=lambda p: abs(p["x"] - best["x"]))[:3]
        used_collapsed = any(p["collapsed"] for p in window)
    window.sort(key=lambda p: p["x"])
    xs = np.array([p["x"] for p in window])
    ys = np.array([p["r"] for p in window])
    ses = np.array([p["se"] for p in window])
    lo, hi = best["x"] - PEAK_CLIP, best["x"] + PEAK_CLIP
    collapsed_above = [p["x"] for p in pts if p["collapsed"] and p["x"] > best["x"]]
    if collapsed_above:
        hi = min(hi, collapsed_above[0])
    peak = fit_peak(xs, ys, lo, hi, best["x"])
    boot = np.array([fit_peak(xs, ys + RNG.normal(0, ses), lo, hi, best["x"])
                     for _ in range(N_BOOT)])

    b95, b90 = basin(pts, i_best, 0.95), basin(pts, i_best, 0.90)
    curv, basin95_fit = parabola_sharpness(xs, ys, best["r"])
    d_dn, d_up = drop_at(pts, best["x"], -1, best["r"]), drop_at(pts, best["x"], +1, best["r"])
    h_dn, h_up = drop_at(pts, best["x"], -0.5, best["r"]), drop_at(pts, best["x"], +0.5, best["r"])
    return {
        "curvature": curv, "basin95_fit": basin95_fit,
        "drop_1oct_down": d_dn, "drop_1oct_up": d_up, "drop_1oct_mean": float(np.nanmean([d_dn, d_up])),
        "drop_half_oct_mean": float(np.nanmean([h_dn, h_up])),
        "pts": pts, "healthy": healthy, "best": best,
        "n_lrs": len(pts), "n_healthy": len(healthy),
        "peak_x": peak, "peak_boot": boot,
        "peak_lo": float(np.percentile(boot, 16)), "peak_hi": float(np.percentile(boot, 84)),
        "peak_sd": float(boot.std()), "fit_used_collapsed": used_collapsed,
        "basin95": b95, "basin90": b90,
        "collapse_x": collapsed_above[0] if collapsed_above else NAN,
        "healthy_edge_x": healthy[-1]["x"],
        "grid_max_x": pts[-1]["x"],
    }


# --------------------------------------------------------------------------- per task
def shared_pow2_grid(sweeps):
    grids = [{p["lr"] for p in s["pts"] if is_pow2(p["lr"])} for s in sweeps.values()]
    return set.intersection(*grids) if grids else set()


def best_on_grid(sweep, grid):
    cands = [p for p in sweep["healthy"] if p["lr"] in grid]
    return max(cands, key=lambda p: p["r"]) if cands else None


def align_shift(ref, other, smax=3.0, ds=0.05, min_overlap=1.0):
    """Shift s (octaves) such that other's peak-normalised curve at x+s best
    matches ref's at x; s > 0 means `other` lives at higher lr. Healthy points only."""
    def curve(sweep):
        hs = sweep["healthy"]
        xs = np.array([p["x"] for p in hs])
        ys = np.array([p["r"] for p in hs]) / sweep["best"]["r"]
        return xs, ys
    xa, ya = curve(ref)
    xb, yb = curve(other)
    best_s, best_err = NAN, math.inf
    for s in np.arange(-smax, smax + ds / 2, ds):
        lo, hi = max(xa[0], xb[0] - s), min(xa[-1], xb[-1] - s)
        if hi - lo < min_overlap:
            continue
        grid = np.arange(lo, hi + 1e-9, ds)
        err = float(np.mean((np.interp(grid, xa, ya) - np.interp(grid + s, xb, yb)) ** 2))
        if err < best_err:
            best_s, best_err = float(s), err
    return best_s, best_err


def analyze_task(sweeps):
    """sweeps: {width: analyze_sweep(...)}; returns per-width transfer rows + slope."""
    widths = sorted(sweeps)
    if REF_WIDTH not in sweeps:
        return [], {}
    ref = sweeps[REF_WIDTH]
    grid = shared_pow2_grid(sweeps)
    ref_best_grid = best_on_grid(ref, grid)
    rows = []
    for w in widths:
        s = sweeps[w]
        best_grid = best_on_grid(s, grid)
        r_at_ref_lr = next((p["r"] for p in s["pts"] if p["lr"] == ref_best_grid["lr"]), NAN)
        r_ref_at_w_lr = next((p["r"] for p in ref["pts"] if p["lr"] == best_grid["lr"]), NAN)
        shift_boot = s["peak_boot"] - ref["peak_boot"]
        align, align_err = align_shift(ref, s)
        rows.append({
            "hidden_size": w,
            "shared_grid_best_lr": best_grid["lr_label"],
            "shared_grid_best_reward": best_grid["r"],
            "shift_disc": best_grid["x"] - ref_best_grid["x"],
            "shift_cont": s["peak_x"] - ref["peak_x"],
            "shift_cont_lo": float(np.percentile(shift_boot, 16)),
            "shift_cont_hi": float(np.percentile(shift_boot, 84)),
            "shift_cont_p_nonzero": float(min(np.mean(shift_boot > 0), np.mean(shift_boot < 0)) * 2),
            "align_shift": align, "align_rmse": math.sqrt(align_err) if align_err < math.inf else NAN,
            "regret_from_512": 1 - r_at_ref_lr / best_grid["r"],
            "regret_to_512": 1 - r_ref_at_w_lr / ref_best_grid["r"],
            "reward_at_512_lr": r_at_ref_lr,
            "collapse_shift": s["collapse_x"] - ref["collapse_x"],
            "basin95_width": s["basin95"]["width"], "basin95_censored": s["basin95"]["censored"],
            "basin90_width": s["basin90"]["width"],
            "peak_to_collapse": s["collapse_x"] - s["peak_x"],
        })
    lw = np.log2(widths)
    peaks = np.array([sweeps[w]["peak_x"] for w in widths])
    slope = float(np.polyfit(lw, peaks, 1)[0]) if len(widths) > 1 else NAN
    boots = np.stack([sweeps[w]["peak_boot"] for w in widths], axis=1)  # (N_BOOT, n_widths)
    slope_boot = np.array([np.polyfit(lw, b, 1)[0] for b in boots]) if len(widths) > 1 else np.array([NAN])
    disc = np.array([best_on_grid(sweeps[w], grid)["x"] for w in widths])
    summary = {
        "slope_cont": slope,
        "slope_lo": float(np.percentile(slope_boot, 16)), "slope_hi": float(np.percentile(slope_boot, 84)),
        "slope_disc": float(np.polyfit(lw, disc, 1)[0]) if len(widths) > 1 else NAN,
        "n_widths": len(widths),
    }
    return rows, summary


# --------------------------------------------------------------------------- output helpers
def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, str):
        return v
    return f"{v:+.{nd}f}" if nd and abs(v) < 10 and not float(v).is_integer() else f"{v:.{nd}f}"


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    print(f"saved {path}")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = collect_runs()
    print(f"{len(runs)} runs loaded")
    run_cols = ["task", "parameterization", "hidden_size", "series", "lr", "lr_label", "run", "n_evals",
                "last_step", "n_eval_prompts", "late_eval_reward", "final_eval_reward", "best_eval_reward",
                "first_eval_reward", "collapsed", "se", "first_eval_len", "late_eval_len", "late_eval_clipped",
                "late_eval_zero_std", "late_eval_entropy", "first_train_step", "first_train_reward",
                "first_train_reward_std", "first_train_len", "first_train_clipped", "first_train_zero_std",
                "first_train_entropy", "late_train_reward", "late_train_len", "late_train_zero_std",
                "late_train_entropy"]
    write_csv(OUT_DIR / "run_metrics.csv", runs, run_cols)

    # ---- per sweep
    sweeps = {}       # (task, param) -> {width: sweep}
    sweep_rows = []
    for task in TASK_ORDER:
        for param in PARAMS:
            by_width = {}
            for width in sorted({r["hidden_size"] for r in runs
                                 if r["task"] == task and r["parameterization"] == param}):
                pts = [r for r in runs if r["task"] == task and r["parameterization"] == param
                       and r["hidden_size"] == width]
                sw = analyze_sweep(pts)
                if sw is None:
                    continue
                by_width[width] = sw
                sft = min(pts, key=lambda p: p["lr"])        # smallest lr ~ SFT policy
                best = sw["best"]
                sweep_rows.append({
                    "task": task, "parameterization": param, "hidden_size": width,
                    "n_lrs": sw["n_lrs"], "n_healthy": sw["n_healthy"],
                    "best_lr": best["lr_label"], "best_reward": best["r"], "best_se": best["se"],
                    "peak_log2lr": sw["peak_x"], "peak_log2lr_lo": sw["peak_lo"], "peak_log2lr_hi": sw["peak_hi"],
                    "peak_sd_octaves": sw["peak_sd"], "fit_used_collapsed": sw["fit_used_collapsed"],
                    "basin95_lo": sw["basin95"]["lo"], "basin95_hi": sw["basin95"]["hi"],
                    "basin95_width": sw["basin95"]["width"], "basin95_censored": sw["basin95"]["censored"],
                    "basin90_width": sw["basin90"]["width"],
                    "basin95_fit": sw["basin95_fit"], "curvature": sw["curvature"],
                    "drop_1oct_down": sw["drop_1oct_down"], "drop_1oct_up": sw["drop_1oct_up"],
                    "drop_1oct_mean": sw["drop_1oct_mean"], "drop_half_oct_mean": sw["drop_half_oct_mean"],
                    "collapse_log2lr": sw["collapse_x"], "healthy_edge_log2lr": sw["healthy_edge_x"],
                    "grid_max_log2lr": sw["grid_max_x"],
                    "sft_lr": sft["lr_label"], "sft_train_reward": sft["first_train_reward"],
                    "sft_eval_reward": sft["first_eval_reward"], "sft_train_len": sft["first_train_len"],
                    "sft_eval_len": sft["first_eval_len"], "sft_zero_std": sft["first_train_zero_std"],
                    "sft_entropy": sft["first_train_entropy"], "sft_clipped": sft["first_train_clipped"],
                    "best_late_eval_len": best["late_eval_len"], "best_late_zero_std": best["late_eval_zero_std"],
                    "best_late_entropy": best["late_eval_entropy"],
                    "gain_over_sft": best["r"] - sft["first_eval_reward"],
                    "rel_gain_over_sft": best["r"] / sft["first_eval_reward"] - 1 if sft["first_eval_reward"] else NAN,
                    "len_ratio_best_over_sft": best["late_eval_len"] / sft["first_eval_len"] if sft["first_eval_len"] else NAN,
                })
            if REF_WIDTH not in by_width:
                print(f"[skip] {task}/{param}: no usable width-{REF_WIDTH} sweep")
                continue
            sweeps[(task, param)] = by_width
    write_csv(OUT_DIR / "sweep_metrics.csv", sweep_rows, list(sweep_rows[0].keys()))

    # ---- per task transfer
    transfer_rows, task_rows = [], []
    for (task, param), by_width in sweeps.items():
        rows, summ = analyze_task(by_width)
        for r in rows:
            transfer_rows.append({"task": task, "parameterization": param, **r})
        sr = next(s for s in sweep_rows if s["task"] == task and s["parameterization"] == param
                  and s["hidden_size"] == REF_WIDTH)
        widths = sorted(by_width)
        big = max(widths)
        row_big = next(r for r in rows if r["hidden_size"] == big)
        # task descriptors: median over widths (they are close), at the reference param
        desc = [s for s in sweep_rows if s["task"] == task and s["parameterization"] == param]
        task_rows.append({
            "task": task, "parameterization": param, "widths": "/".join(map(str, widths)),
            **summ,
            "shift_disc_512_to_max": row_big["shift_disc"],
            "shift_cont_512_to_max": row_big["shift_cont"],
            "shift_cont_lo": row_big["shift_cont_lo"], "shift_cont_hi": row_big["shift_cont_hi"],
            "align_shift_512_to_max": row_big["align_shift"],
            "regret_from_512_at_max": row_big["regret_from_512"],
            "regret_to_512_from_max": row_big["regret_to_512"],
            "collapse_shift_512_to_max": row_big["collapse_shift"],
            "mean_abs_shift_cont": float(np.mean([abs(r["shift_cont"]) for r in rows if r["hidden_size"] != REF_WIDTH])),
            "max_regret_from_512": float(np.nanmax([r["regret_from_512"] for r in rows if r["hidden_size"] != REF_WIDTH])),
            "basin95_width_512": sr["basin95_width"], "basin95_censored_512": sr["basin95_censored"],
            "basin95_width_median": float(np.median([s["basin95_width"] for s in desc])),
            "basin95_fit_median": float(np.nanmedian([s["basin95_fit"] for s in desc])),
            "basin95_fit_512": sr["basin95_fit"],
            "curvature_median": float(np.nanmedian([s["curvature"] for s in desc])),
            "drop_1oct_median": float(np.nanmedian([s["drop_1oct_mean"] for s in desc])),
            "drop_1oct_up_median": float(np.nanmedian([s["drop_1oct_up"] for s in desc])),
            "drop_1oct_down_median": float(np.nanmedian([s["drop_1oct_down"] for s in desc])),
            "drop_half_oct_median": float(np.nanmedian([s["drop_half_oct_mean"] for s in desc])),
            "peak_to_collapse_512": rows[0]["peak_to_collapse"],
            "sft_len_median": float(np.median([s["sft_train_len"] for s in desc])),
            "sft_train_reward_median": float(np.median([s["sft_train_reward"] for s in desc])),
            "sft_eval_reward_median": float(np.median([s["sft_eval_reward"] for s in desc])),
            "sft_zero_std_median": float(np.median([s["sft_zero_std"] for s in desc])),
            "sft_entropy_median": float(np.median([s["sft_entropy"] for s in desc])),
            "best_reward_median": float(np.median([s["best_reward"] for s in desc])),
            "best_len_median": float(np.median([s["best_late_eval_len"] for s in desc])),
            "gain_over_sft_median": float(np.median([s["gain_over_sft"] for s in desc])),
            "rel_gain_median": float(np.median([s["rel_gain_over_sft"] for s in desc])),
            "best_se_median": float(np.median([s["best_se"] for s in desc])),
            "peak_sd_median": float(np.median([s["peak_sd_octaves"] for s in desc])),
        })
    write_csv(OUT_DIR / "transfer_by_width.csv", transfer_rows, list(transfer_rows[0].keys()))
    write_csv(OUT_DIR / "transfer_by_task.csv", task_rows, list(task_rows[0].keys()))

    # ---- correlations (descriptive: n is 5 tasks per parameterization, 10 pooled)
    transfer_metrics = ["mean_abs_shift_cont", "shift_cont_512_to_max", "align_shift_512_to_max",
                        "max_regret_from_512", "collapse_shift_512_to_max", "basin95_width_median",
                        "basin95_fit_median", "curvature_median", "drop_1oct_median", "drop_half_oct_median", "slope_cont"]
    difficulty_metrics = ["sft_len_median", "sft_train_reward_median", "sft_eval_reward_median", "sft_zero_std_median",
                          "sft_entropy_median", "best_reward_median", "gain_over_sft_median", "rel_gain_median"]
    corr_rows = []
    for subset_name, subset in [("pooled", task_rows)] + [(p, [t for t in task_rows if t["parameterization"] == p]) for p in PARAMS]:
        for tm in transfer_metrics:
            for dm in difficulty_metrics:
                x = np.array([t[dm] for t in subset], dtype=float)
                y = np.array([t[tm] for t in subset], dtype=float)
                if tm in ("shift_cont_512_to_max", "align_shift_512_to_max", "collapse_shift_512_to_max"):
                    y = np.abs(y)
                    tm_name = f"abs_{tm}"
                else:
                    tm_name = tm
                ok = ~(np.isnan(x) | np.isnan(y))
                if ok.sum() < 4:
                    continue
                rho, p = stats.spearmanr(x[ok], y[ok])
                corr_rows.append({"subset": subset_name, "transfer_metric": tm_name, "difficulty_metric": dm,
                                  "n": int(ok.sum()), "spearman_rho": float(rho), "p_value": float(p)})
    write_csv(OUT_DIR / "correlations.csv", corr_rows, list(corr_rows[0].keys()))

    # ---- markdown summary
    lines = ["# GRPO learning-rate transfer across width, by task", ""]
    lines.append("Late eval reward = mean of the last two evals. Optimum = parabola vertex in log2(lr) "
                 "(healthy points within ±1.25 octaves of the argmax, plus the collapsed neighbour when the argmax is the last healthy lr), ±1σ from a binomial bootstrap over "
                 "eval prompts. Shifts are in octaves relative to width 512; slope is octaves per doubling "
                 "of width (0 = perfect transfer, −1 = SP hidden-layer theory).")
    lines.append("")
    lines.append("## Difficulty descriptors of the SFT policy (smallest-lr run, first logging window; median over widths)")
    lines.append("")
    hdr = ["task", "param", "compl. len", "train reward", "eval reward", "zero-var groups", "entropy", "best reward", "gain", "len at best"]
    lines.append(md_table(hdr, [[TASK_TITLE[t["task"]], PARAM_LABEL[t["parameterization"]],
                                f"{t['sft_len_median']:.0f}", f"{t['sft_train_reward_median']:.3f}",
                                f"{t['sft_eval_reward_median']:.3f}", f"{t['sft_zero_std_median']:.2f}",
                                f"{t['sft_entropy_median']:.2f}", f"{t['best_reward_median']:.3f}",
                                f"{t['gain_over_sft_median']:+.3f}", f"{t['best_len_median']:.0f}"] for t in task_rows]))
    lines.append("")
    lines.append("## Optimum lr by width (shared power-of-two grid argmax; continuous estimate in brackets, log2)")
    lines.append("")
    hdr = ["task", "param"] + [str(w) for w in (512, 1024, 2048)] + ["slope (oct/doubling) ±1σ", "collapse edge 512/1024/2048"]
    body = []
    for t in task_rows:
        cells = [TASK_TITLE[t["task"]], PARAM_LABEL[t["parameterization"]]]
        for w in (512, 1024, 2048):
            s = next((s for s in sweep_rows if s["task"] == t["task"] and s["parameterization"] == t["parameterization"] and s["hidden_size"] == w), None)
            tr = next((r for r in transfer_rows if r["task"] == t["task"] and r["parameterization"] == t["parameterization"] and r["hidden_size"] == w), None)
            cells.append("–" if s is None else f"{tr['shared_grid_best_lr']} [{s['peak_log2lr']:.2f} ± {s['peak_sd_octaves']:.2f}]")
        cells.append(f"{t['slope_cont']:+.2f} [{t['slope_lo']:+.2f}, {t['slope_hi']:+.2f}]")
        ce = []
        for w in (512, 1024, 2048):
            s = next((s for s in sweep_rows if s["task"] == t["task"] and s["parameterization"] == t["parameterization"] and s["hidden_size"] == w), None)
            ce.append("–" if s is None else ("none" if math.isnan(s["collapse_log2lr"]) else f"2^{s['collapse_log2lr']:.0f}"))
        cells.append("/".join(ce))
        body.append(cells)
    lines.append(md_table(hdr, body))
    lines.append("")
    lines.append("## Transfer 512 → 2048")
    lines.append("")
    hdr = ["task", "param", "shift (grid)", "shift (parabola) ±1σ", "curve-alignment shift", "regret reusing 512 lr at 2048", "regret reusing 2048 lr at 512", "collapse shift", "basin95 width @512", "reward lost ±1 oct (median over widths)", "peak→collapse @512"]
    body = []
    for t in task_rows:
        body.append([TASK_TITLE[t["task"]], PARAM_LABEL[t["parameterization"]],
                     f"{t['shift_disc_512_to_max']:+.0f}",
                     f"{t['shift_cont_512_to_max']:+.2f} [{t['shift_cont_lo']:+.2f}, {t['shift_cont_hi']:+.2f}]",
                     f"{t['align_shift_512_to_max']:+.2f}",
                     f"{100*t['regret_from_512_at_max']:.1f}%", f"{100*t['regret_to_512_from_max']:.1f}%",
                     fmt(t["collapse_shift_512_to_max"], 0),
                     f"{t['basin95_width_512']:.2f}{'*' if t['basin95_censored_512'] else ''}",
                     f"{100*t['drop_1oct_median']:.0f}%",
                     fmt(t["peak_to_collapse_512"], 2)])
    lines.append(md_table(hdr, body))
    lines.append("")
    lines.append("## Spearman rho (p) between transfer metrics (rows) and difficulty descriptors (columns)")
    lines.append("")
    show_t = [("mean_abs_shift_cont", "|optimum shift| (mean over widths)"),
              ("abs_shift_cont_512_to_max", "|optimum shift| 512→2048"),
              ("abs_align_shift_512_to_max", "|curve-alignment shift| 512→2048"),
              ("max_regret_from_512", "max regret reusing 512 lr"),
              ("basin95_width_median", "95% basin width (interpolated)"),
              ("drop_1oct_median", "reward lost 1 octave off-optimum"),
              ("drop_half_oct_median", "reward lost 0.5 octave off-optimum")]
    show_d = [("sft_len_median", "compl. len"), ("sft_eval_reward_median", "SFT eval reward"),
              ("sft_zero_std_median", "zero-var groups"), ("sft_entropy_median", "entropy"),
              ("best_reward_median", "best reward"), ("gain_over_sft_median", "gain"), ("rel_gain_median", "rel. gain")]
    for subset_name in ("pooled", "completep", "baseline"):
        n = next((c["n"] for c in corr_rows if c["subset"] == subset_name), 0)
        lines.append(f"**{subset_name}** (n = {n})")
        lines.append("")
        body = []
        for tm, tlab in show_t:
            cells = [tlab]
            for dm, _ in show_d:
                c = next((c for c in corr_rows if c["subset"] == subset_name and c["transfer_metric"] == tm
                          and c["difficulty_metric"] == dm), None)
                cells.append("–" if c is None else f"{c['spearman_rho']:+.2f} ({c['p_value']:.2f})")
            body.append(cells)
        lines.append(md_table(["transfer metric"] + [d for _, d in show_d], body))
        lines.append("")
    summary = "\n".join(lines)
    (OUT_DIR / "summary.md").write_text(summary + "\n")
    print(summary)

    if not args.no_plots:
        from plot_grpo_task_transfer_figures import make_figures
        make_figures(runs, sweeps, sweep_rows, transfer_rows, task_rows, OUT_DIR)


if __name__ == "__main__":
    main()
