#!/usr/bin/env python
"""GRPO learning-rate transfer across DEPTH on GSM8k-Aug at width 2048.

Three chains of runs share the width-2048 GRPO recipe (ng8, total batch 128,
max_completion_length 256, eval every 400 steps) and differ in how the SFT
starting point was built:

  completep_sft3e-3   CompleteP, eta0 = 1e-3 pretrain, SFT lr 3e-3, GRPO 5000 steps
                      (the current chain; depth 16 starts from the 49k-step pretrain
                      checkpoint because that pretrain died at 49k of 57k steps)
  baseline_sft5e-4    standard parameterization, eta0 = 5e-4 pretrain, SFT lr 5e-4,
                      GRPO 5000 steps (depth 16 from the 50k-step checkpoint)
  completep_sft3e-4   the superseded CompleteP chain: eta0 = 5e-4 pretrain, SFT lr
                      3e-4, GRPO 3000 steps; GRPO started at 1-3% accuracy
  completep_sft3e-3_3000steps
                      depth 8 only: the width-study runs on the SAME SFT checkpoint
                      as completep_sft3e-3 but 3000 GRPO steps (step-count control)

Runs are addressed by explicit name templates (the depth-8 width-study runs and the
superseded eta0 = 3e-3 pretrain runs share the "gen8_depth8_2048_lr" suffix, so a
suffix regex would mix chains).

Per (chain, depth) the sweep metrics of analyze_grpo_task_transfer are reused
(grid argmax, parabola optimum with bootstrap, basin width, collapse edge, reward
lost one octave off-optimum); per chain the optimum's shift from depth 8 to 12 and
16, its slope per doubling of depth, the curve-alignment shift and the regret of
reusing the depth-8 lr at depth 16.

Writes CSVs, summary.md and figures to results/grpo_gsm8k_depth_lr_transfer/sft3e-3/.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_grpo_task_transfer import (  # noqa: E402
    COLLAPSE_THRESHOLD, OUTPUTS, REPO_ROOT, NAN, align_shift, analyze_sweep, best_on_grid,
    fmt, is_pow2, load_run, lr_label, md_table, shared_pow2_grid, write_csv,
)

OUT_DIR = REPO_ROOT / "results" / "grpo_gsm8k_depth_lr_transfer" / "sft3e-3"
WIDTH = 2048
DEPTHS = (8, 12, 16)
REF_DEPTH = 8
POW2 = {e: f"{2.0 ** e:.20f}".rstrip("0") for e in range(-19, -10)}
# exact decimals as they appear in run names
POW2 = {-19: "0.0000019073486328125", -18: "0.000003814697265625", -17: "0.00000762939453125",
        -16: "0.0000152587890625", -15: "0.000030517578125", -14: "0.00006103515625",
        -13: "0.0001220703125", -12: "0.000244140625", -11: "0.00048828125"}
DECADES = ["1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]

CHAINS = {
    "completep_sft3e-3": {
        "label": "CompleteP · SFT lr 3e-3 · 5000 steps (current)",
        "short": "CompleteP, SFT 3e-3",
        "param": "completep", "sft_lr": 3e-3, "grpo_steps": 5000,
        "lrs": [POW2[e] for e in range(-17, -10)],
        "templates": {
            8: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3_GSM8k-Aug_lr3e-3_2048_depth8"
                "_3000steps_lr3e-3_lr{lr}_ng8_gsm8k_aug_gen8_depth8_2048_pre1e-3_5000steps_lr{lr}"),
            12: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth12_200k_fineweb_wd_lr1e-3_GSM8k-Aug_lr3e-3_2048_depth12"
                 "_3000steps_lr3e-3_lr{lr}_ng8_gsm8k_aug_gen8_depth12_2048_pre1e-3_5000steps_lr{lr}"),
            16: ("grpo_finetune_checkpoint-49000_GSM8k-Aug_lr3e-3_2048_depth16_pre1e-3_3000steps_lr3e-3"
                 "_lr{lr}_ng8_gsm8k_aug_gen8_depth16_2048_pre1e-3_5000steps_lr{lr}"),
        },
    },
    "baseline_sft5e-4": {
        "label": "Standard param. · SFT lr 5e-4 · 5000 steps",
        "short": "baseline (SP), SFT 5e-4",
        "param": "baseline", "sft_lr": 5e-4, "grpo_steps": 5000,
        "lrs": [POW2[e] for e in range(-19, -10)],
        "templates": {
            8: ("grpo_finetune_pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4"
                "_2048_depth8_baseline_lr{lr}_ng8_gsm8k_aug_gen8_depth8_2048_baseline_lr{lr}"),
            12: ("grpo_finetune_checkpoint-47882_GSM8k-Aug_lr5e-4_2048_depth12_baseline_lr{lr}"
                 "_ng8_gsm8k_aug_gen8_depth12_2048_baseline_lr{lr}"),
            16: ("grpo_finetune_checkpoint-50000_GSM8k-Aug_lr5e-4_2048_depth16_baseline_lr{lr}"
                 "_ng8_gsm8k_aug_gen8_depth16_2048_baseline_lr{lr}"),
        },
    },
    "completep_sft3e-4": {
        "label": "CompleteP · SFT lr 3e-4 · 3000 steps (superseded)",
        "short": "CompleteP, SFT 3e-4 (old)",
        "param": "completep", "sft_lr": 3e-4, "grpo_steps": 3000,
        "lrs": DECADES + [POW2[e] for e in (-19, -16, -15)],
        "templates": {
            8: "grpo_finetune_checkpoint-38601_GSM8k-Aug_lr3e-4_2048_depth8_lr{lr}_ng8_gsm8k_aug_gen8_depth8_2048_lr{lr}",
            12: "grpo_finetune_checkpoint-47882_GSM8k-Aug_lr3e-4_2048_depth12_lr{lr}_ng8_gsm8k_aug_gen8_depth12_2048_lr{lr}",
            16: "grpo_finetune_checkpoint-50000_GSM8k-Aug_lr3e-4_2048_depth16_lr{lr}_ng8_gsm8k_aug_gen8_depth16_2048_lr{lr}",
        },
    },
    "completep_sft3e-3_3000steps": {
        "label": "CompleteP · SFT lr 3e-3 · 3000 steps (depth 8 control)",
        "short": "CompleteP, SFT 3e-3, 3000 steps",
        "param": "completep", "sft_lr": 3e-3, "grpo_steps": 3000,
        "lrs": [POW2[e] for e in range(-17, -10)],
        "templates": {
            8: ("grpo_finetune_pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3_GSM8k-Aug_lr3e-3_2048_depth8"
                "_3000steps_lr3e-3_lr{lr}_ng8_gsm8k_aug_gen8_depth8_2048_pre1e-3_lr{lr}"),
        },
    },
}
MAIN_CHAINS = ("baseline_sft5e-4", "completep_sft3e-3", "completep_sft3e-4")


def collect_runs():
    runs = []
    for chain, spec in CHAINS.items():
        for depth, template in spec["templates"].items():
            for lr_str in spec["lrs"]:
                run_name = template.format(lr=lr_str)
                metrics = load_run(run_name)
                if metrics is None:
                    continue
                lr = float(lr_str)
                r = metrics["late_eval_reward"]
                runs.append({
                    "chain": chain, "depth": depth, "lr": lr, "lr_label": lr_label(lr), "x": math.log2(lr),
                    "r": r, "collapsed": r < COLLAPSE_THRESHOLD,
                    "se": math.sqrt(max(r * (1 - r), 1e-4) / metrics["n_eval_prompts"]),
                    "run": run_name, **metrics,
                })
    return runs


def analyze_chain(by_depth):
    depths = sorted(by_depth)
    ref = by_depth[REF_DEPTH]
    grid = shared_pow2_grid(by_depth)
    ref_best = best_on_grid(ref, grid)
    rows = []
    for d in depths:
        s = by_depth[d]
        best_grid = best_on_grid(s, grid)
        r_at_ref_lr = next((p["r"] for p in s["pts"] if p["lr"] == ref_best["lr"]), NAN)
        r_ref_at_d_lr = next((p["r"] for p in ref["pts"] if p["lr"] == best_grid["lr"]), NAN)
        shift_boot = s["peak_boot"] - ref["peak_boot"]
        align, _ = align_shift(ref, s)
        rows.append({
            "depth": d,
            "shared_grid_best_lr": best_grid["lr_label"], "shared_grid_best_reward": best_grid["r"],
            "shift_disc": best_grid["x"] - ref_best["x"],
            "shift_cont": s["peak_x"] - ref["peak_x"],
            "shift_cont_lo": float(np.percentile(shift_boot, 16)),
            "shift_cont_hi": float(np.percentile(shift_boot, 84)),
            "align_shift": align,
            "regret_from_depth8": 1 - r_at_ref_lr / best_grid["r"],
            "regret_to_depth8": 1 - r_ref_at_d_lr / ref_best["r"],
            "collapse_shift": s["collapse_x"] - ref["collapse_x"],
            "peak_to_collapse": s["collapse_x"] - s["peak_x"],
        })
    ld = np.log2(depths)
    peaks = np.array([by_depth[d]["peak_x"] for d in depths])
    boots = np.stack([by_depth[d]["peak_boot"] for d in depths], axis=1)
    slope_boot = np.array([np.polyfit(ld, b, 1)[0] for b in boots])
    return rows, {
        "slope_cont": float(np.polyfit(ld, peaks, 1)[0]),
        "slope_lo": float(np.percentile(slope_boot, 16)), "slope_hi": float(np.percentile(slope_boot, 84)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = collect_runs()
    print(f"{len(runs)} runs loaded")
    write_csv(OUT_DIR / "run_metrics.csv", runs,
              ["chain", "depth", "lr", "lr_label", "run", "n_evals", "last_step", "n_eval_prompts",
               "late_eval_reward", "final_eval_reward", "best_eval_reward", "first_eval_reward", "collapsed", "se",
               "first_eval_len", "late_eval_len", "late_eval_clipped", "late_eval_zero_std", "late_eval_entropy",
               "first_train_step", "first_train_reward", "first_train_len", "first_train_zero_std",
               "first_train_entropy", "late_train_reward", "late_train_len", "late_train_zero_std",
               "late_train_entropy"])

    sweeps, sweep_rows = {}, []
    for chain in CHAINS:
        by_depth = {}
        for depth in DEPTHS:
            pts = [r for r in runs if r["chain"] == chain and r["depth"] == depth]
            if not pts:
                continue
            sw = analyze_sweep(pts)
            if sw is None:
                print(f"[skip] {chain} depth {depth}: fewer than 2 healthy lrs")
                continue
            by_depth[depth] = sw
            sft = min(pts, key=lambda p: p["lr"])
            best = sw["best"]
            sweep_rows.append({
                "chain": chain, "depth": depth, "n_lrs": sw["n_lrs"], "n_healthy": sw["n_healthy"],
                "best_lr": best["lr_label"], "best_reward": best["r"], "best_se": best["se"],
                "peak_log2lr": sw["peak_x"], "peak_log2lr_lo": sw["peak_lo"], "peak_log2lr_hi": sw["peak_hi"],
                "peak_sd_octaves": sw["peak_sd"], "fit_used_collapsed": sw["fit_used_collapsed"],
                "basin95_width": sw["basin95"]["width"], "basin95_censored": sw["basin95"]["censored"],
                "drop_1oct_down": sw["drop_1oct_down"], "drop_1oct_up": sw["drop_1oct_up"],
                "collapse_log2lr": sw["collapse_x"], "healthy_edge_log2lr": sw["healthy_edge_x"],
                "sft_lr_run": sft["lr_label"], "sft_eval_reward": sft["first_eval_reward"],
                "sft_train_reward": sft["first_train_reward"], "sft_train_len": sft["first_train_len"],
                "best_late_eval_len": best["late_eval_len"], "gain_over_sft": best["r"] - sft["first_eval_reward"],
                "best_eval_curve": " ".join(f"{s}:{r:.3f}" for s, r in best["eval_curve"]),
            })
        if by_depth:
            sweeps[chain] = by_depth
    write_csv(OUT_DIR / "sweep_metrics.csv", sweep_rows, list(sweep_rows[0].keys()))

    transfer_rows, chain_rows = [], []
    for chain, by_depth in sweeps.items():
        if REF_DEPTH not in by_depth or len(by_depth) < 2:
            continue
        rows, summ = analyze_chain(by_depth)
        for r in rows:
            transfer_rows.append({"chain": chain, **r})
        r16 = next((r for r in rows if r["depth"] == 16), None)
        chain_rows.append({"chain": chain, **summ,
                           "shift_disc_8_to_16": r16["shift_disc"] if r16 else NAN,
                           "shift_cont_8_to_16": r16["shift_cont"] if r16 else NAN,
                           "shift_cont_lo": r16["shift_cont_lo"] if r16 else NAN,
                           "shift_cont_hi": r16["shift_cont_hi"] if r16 else NAN,
                           "align_shift_8_to_16": r16["align_shift"] if r16 else NAN,
                           "regret_from_depth8_at_16": r16["regret_from_depth8"] if r16 else NAN,
                           "regret_to_depth8_from_16": r16["regret_to_depth8"] if r16 else NAN,
                           "collapse_shift_8_to_16": r16["collapse_shift"] if r16 else NAN})
    write_csv(OUT_DIR / "transfer_by_depth.csv", transfer_rows, list(transfer_rows[0].keys()))
    write_csv(OUT_DIR / "transfer_by_chain.csv", chain_rows, list(chain_rows[0].keys()))

    # ---------------- markdown summary
    L = ["# GRPO lr transfer across depth, GSM8k-Aug, width 2048", ""]
    L.append("Late eval reward = mean of the last two evals (GSM8k test, 1319 prompts, SE ≈ 0.013 at reward 0.4). "
             "Optimum = parabola vertex in log2(lr) with a binomial bootstrap (±1σ). Shifts in octaves relative to "
             "depth 8; slope in octaves per doubling of depth (0 = perfect transfer).")
    L.append("")
    L.append("## Reward by GRPO lr (late eval reward; × = collapsed)")
    L.append("")
    for chain in CHAINS:
        if chain not in sweeps:
            continue
        exps = sorted({round(p["x"]) if is_pow2(p["lr"]) else p["x"] for d in sweeps[chain] for p in sweeps[chain][d]["pts"]},
                      key=float)
        labels = [lr_label(2.0 ** e) if isinstance(e, int) else f"{2.0 ** e:g}" for e in exps]
        L.append(f"**{CHAINS[chain]['label']}**")
        L.append("")
        body = []
        for d in sorted(sweeps[chain]):
            pts = {(round(p["x"]) if is_pow2(p["lr"]) else p["x"]): p for p in sweeps[chain][d]["pts"]}
            cells = [str(d)]
            for e in exps:
                p = pts.get(e)
                cells.append("" if p is None else (f"{p['r']:.3f}" + ("×" if p["collapsed"] else "")))
            body.append(cells)
        L.append(md_table(["depth"] + labels, body))
        L.append("")
    L.append("## Optimum, basin and starting point per depth")
    L.append("")
    hdr = ["chain", "depth", "grid best lr", "peak reward", "parabola optimum (log2 ±1σ)", "basin95 width", "lost −1 oct / +1 oct",
           "collapse lr", "SFT-start eval reward", "gain", "compl. len SFT→best"]
    body = []
    for s in sweep_rows:
        body.append([CHAINS[s["chain"]]["short"], s["depth"], s["best_lr"], f"{s['best_reward']:.3f}",
                     f"{s['peak_log2lr']:.2f} ± {s['peak_sd_octaves']:.2f}",
                     f"{s['basin95_width']:.2f}{'*' if s['basin95_censored'] else ''}",
                     f"{100 * s['drop_1oct_down']:.0f}% / " + ("–" if math.isnan(s["drop_1oct_up"]) else f"{100 * s['drop_1oct_up']:.0f}%"),
                     "none" if math.isnan(s["collapse_log2lr"]) else f"2^{s['collapse_log2lr']:.0f}",
                     f"{s['sft_eval_reward']:.3f}", f"{s['gain_over_sft']:+.3f}",
                     f"{s['sft_train_len']:.0f} → {s['best_late_eval_len']:.0f}"])
    L.append(md_table(hdr, body))
    L.append("")
    L.append("## Transfer depth 8 → 12 → 16")
    L.append("")
    hdr = ["chain", "depth", "shift (grid)", "shift (parabola) ±1σ", "alignment shift", "regret reusing depth-8 lr", "regret reusing this lr at depth 8", "collapse shift", "peak→collapse"]
    body = []
    for t in transfer_rows:
        body.append([CHAINS[t["chain"]]["short"], t["depth"], f"{t['shift_disc']:+.0f}",
                     f"{t['shift_cont']:+.2f} [{t['shift_cont_lo']:+.2f}, {t['shift_cont_hi']:+.2f}]",
                     fmt(t["align_shift"], 2), f"{100 * t['regret_from_depth8']:.1f}%", f"{100 * t['regret_to_depth8']:.1f}%",
                     fmt(t["collapse_shift"], 0), fmt(t["peak_to_collapse"], 2)])
    L.append(md_table(hdr, body))
    L.append("")
    hdr = ["chain", "slope (oct / doubling of depth) ±1σ", "shift 8→16 (grid)", "shift 8→16 (parabola)", "max regret reusing depth-8 lr"]
    L.append(md_table(hdr, [[CHAINS[c["chain"]]["short"], f"{c['slope_cont']:+.2f} [{c['slope_lo']:+.2f}, {c['slope_hi']:+.2f}]",
                             f"{c['shift_disc_8_to_16']:+.0f}", f"{c['shift_cont_8_to_16']:+.2f}",
                             f"{100 * max(t['regret_from_depth8'] for t in transfer_rows if t['chain'] == c['chain']):.1f}%"]
                            for c in chain_rows]))
    summary = "\n".join(L)
    (OUT_DIR / "summary.md").write_text(summary + "\n")
    print(summary)

    if not args.no_plots:
        from plot_grpo_gsm8k_depth_transfer_figures import make_figures
        make_figures(runs, sweeps, sweep_rows, CHAINS, MAIN_CHAINS, OUT_DIR)


if __name__ == "__main__":
    main()
