#!/usr/bin/env python
"""Measure alignment exponents on (start, trained) checkpoint pairs and write a learning-rate spec.

For every weight matrix W (input h, dW = W_t - W_0, dh = h_t - h_0 on a fixed batch of task
sequences) this reports the exponents of Shigida et al. (arXiv 2604.27077, Def. 3.1)

    alpha = log_din rms(dW h_0)  / (rms(dW)  rms(h_0))
    omega = log_din rms(W_0 dh)  / (rms(W_0) rms(dh))
    nu    = log_din rms(dW dh)   / (rms(dW)  rms(dh))

averaged over layers per matrix type (q, k, v, o, gate, up, down, unembed, embed).  The measurement
itself is ``probe_grpo_alignment.probe_checkpoint``; this script adds the KodCode batch, works on
explicit checkpoint paths instead of the LR-sweep registry, and turns the result into the
``AlignmentSpec`` that ``train_grpo.py --alignment_spec`` consumes:

    a(type) = clip(max{alpha, nu}, 1/2, 1)          (the paper's eta ~ d^-max{alpha, nu})

Usage (one --pair per trained checkpoint, "label:start_dir:trained_dir"):

    python src/practical/measure_alignment.py --task kodcode \\
        --pair w512:outputs/<SFT 512>:outputs/<GRPO 512 run> \\
        --pair w2048:outputs/<SFT 2048>:outputs/<GRPO 2048 run> \\
        --out-csv results/practical_alignment_lr/alignment/kodcode_completep.csv \\
        --spec-from w512 --spec-name measured_w512 \\
        --write-spec scripts/config/practical/kodcode_measured_w512.json

With two labels of different width, ``--fit a,b`` also prints the exponent fitted across the two
widths, d log R / d log fan_in with R = rms(dW h) / (rms(dW) rms(h)): the number the scaling
argument is about, available only when a run at the larger width already exists.

``--feature-relative BASE,TARGET`` writes the feature-relative spec instead (see
``alignment_lr``): explicit learning-rate factors S(target) / S(base) per matrix type with
S = rms(W_0 h_0) / (din^a rms(h_0)) measured on the two *start* checkpoints, ``a`` being the
exponents of ``--spec-from``.  Only the start checkpoint of TARGET is used, so any pair whose
START_DIR is the target model will do (no trained target model is needed for the rule itself).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from practical.alignment_lr import (  # noqa: E402
    FULL_ALIGNMENT, MATRIX_TYPES, NO_ALIGNMENT, AlignmentSpec, base_fan_in_from_config)

REPO = SRC.parent
TYPES = ("embed",) + MATRIX_TYPES
ID_FIELDS = ["label", "task", "hidden_size", "init", "ckpt"]
KODCODE = {"name": "KodCode/KodCode-Light-RL-10K", "n_seqs": 128, "max_len": 768}


# ----------------------------------------------------------------------------- data

def kodcode_sequences(tokenizer, n_seqs=KODCODE["n_seqs"], max_len=KODCODE["max_len"], seed=0):
    """[(prompt_ids, full_ids)] in the KodCode SFT format `Question: {q}\\nAnswer: {r1_solution}<eos>` (easy rows)."""
    from datasets import load_dataset

    ds = load_dataset(KODCODE["name"], split="train")
    easy = [i for i, d in enumerate(ds["gpt_difficulty"]) if d == "easy"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(easy, size=min(n_seqs, len(easy)), replace=False)
    seqs = []
    for i in idx:
        r = ds[int(i)]
        prompt = f"Question: {r['question']}\nAnswer:"
        full = f"{prompt} {r['r1_solution']}{tokenizer.eos_token}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        f_ids = tokenizer.encode(full, add_special_tokens=False)[:max_len]
        seqs.append((p_ids, f_ids))
    return seqs


def build_sequences(task, tokenizer, seed=0):
    if task == "kodcode":
        return kodcode_sequences(tokenizer, seed=seed)
    import probe_grpo_alignment as probe

    return probe.build_sequences(task, tokenizer, seed)


# ----------------------------------------------------------------------------- measurement

def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def measure(pairs, task, out_csv, device="cuda:0", batch_size=8, seed=0):
    """Append one row per (label, weight matrix) to out_csv; labels already present are skipped."""
    import torch
    from transformers import AutoTokenizer

    import probe_grpo_alignment as probe

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ID_FIELDS + [f for f in probe.FIELDS if f not in
                          ("task", "arm", "hidden_size", "lr", "lr_log2", "step", "run", "data")]
    done = set()
    if out_csv.exists() and out_csv.stat().st_size:
        with open(out_csv) as f:
            done = {r["label"] for r in csv.DictReader(f)}
    todo = [p for p in pairs if p[0] not in done]
    if not todo:
        print(f"[measure] all {len(pairs)} labels already in {out_csv}", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(resolve(todo[0][1]), use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = build_sequences(task, tokenizer, seed)
    print(f"[measure] {task}: {len(seqs)} sequences, {sum(len(f) for _, f in seqs)} tokens", flush=True)

    write_header = not out_csv.exists() or out_csv.stat().st_size == 0
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        cur_init, model0 = None, None
        for label, init, ckpt in todo:
            t0 = time.time()
            if init != cur_init:
                del model0
                torch.cuda.empty_cache()
                model0 = probe.load_model(resolve(init), device)
                cur_init = init
            modelt = probe.load_model(resolve(ckpt), device)
            rows = probe.probe_checkpoint(model0, modelt, seqs, pad_id, device, batch_size)
            base = {"label": label, "task": task, "hidden_size": int(model0.config.hidden_size),
                    "init": str(init), "ckpt": str(ckpt)}
            for r in rows:
                writer.writerow({**base, **r})
            f.flush()
            del modelt
            torch.cuda.empty_cache()
            print(f"[measure] {label}: {len(rows)} matrices in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- summaries

def read_rows(csv_path):
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def _mean(rows, key):
    vals = [float(r[key]) for r in rows if r[key] not in ("", "nan")]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def by_type(rows, label):
    """matrix type -> {alpha, alpha_t, nu, omega, ...} layer means for one label."""
    grouped = defaultdict(list)
    for r in rows:
        if r["label"] == label:
            grouped[r["group"]].append(r)
    out = {}
    for t in TYPES:
        rs = grouped.get(t)
        if not rs:
            continue
        out[t] = {
            "alpha": _mean(rs, "alpha_0"), "alpha_t": _mean(rs, "alpha_t"), "nu": _mean(rs, "nu"),
            "omega": _mean(rs, "omega"), "rel_dW": _mean(rs, "rel_dW"),
            "rel_out_change": _mean(rs, "rel_out_change"), "rel_in_change": _mean(rs, "rel_in_change"),
            "rms_dW": _mean(rs, "rms_dW"), "din": int(float(rs[0]["din"])), "n_layers": len(rs),
            # geometric means of the alignment ratios R = rms(dW h)/(rms(dW) rms(h)), for width fits
            "log_R_alpha": float(np.mean([math.log(float(r["rms_dWh0"]) / (float(r["rms_dW"]) * float(r["rms_h0"])))
                                          for r in rs])),
            "log_R_nu": (float(np.mean([math.log(float(r["rms_dWdh"]) / (float(r["rms_dW"]) * float(r["rms_dh"])))
                                        for r in rs])) if t != "embed" else float("nan")),
        }
    return out


def spec_exponents(summary, lo=NO_ALIGNMENT, hi=FULL_ALIGNMENT):
    """a(type) = clip(max{alpha, nu}, lo, hi) for the hidden matrices and the unembedding."""
    out = {}
    for t in MATRIX_TYPES:
        if t in summary:
            a = max(v for v in (summary[t]["alpha"], summary[t]["nu"]) if math.isfinite(v))
            out[t] = round(min(max(a, lo), hi), 4)
    return out


def fit_across_widths(summary_a, summary_b):
    """Exponent of the alignment ratio between two widths, per matrix type whose fan-in changes."""
    out = {}
    for t in TYPES:
        if t not in summary_a or t not in summary_b:
            continue
        da, db = summary_a[t]["din"], summary_b[t]["din"]
        if da == db or t == "embed":
            continue
        dl = math.log(db / da)
        out[t] = {"alpha_fit": (summary_b[t]["log_R_alpha"] - summary_a[t]["log_R_alpha"]) / dl,
                  "nu_fit": (summary_b[t]["log_R_nu"] - summary_a[t]["log_R_nu"]) / dl}
    return out


def feature_relative_multipliers(rows, base_label, target_label, exponents):
    """matrix type -> S(target)/S(base), S = rms(W0 h0) / (din^a rms(h0)) on the start checkpoints.

    Geometric mean over layers of the per-layer ratio when both models have the same layers,
    otherwise the ratio of the per-type geometric means.  The embedding (one-hot input, same
    vocabulary) reduces to the ratio of the rms of the embedding rows of the tokens that occur.
    """
    def log_S(r, t):
        a = exponents.get(t, FULL_ALIGNMENT) if t != "embed" else 0.0
        return (math.log(float(r["rms_W0h0"])) - math.log(float(r["rms_h0"]))
                - a * math.log(float(r["din"])))

    def per_layer(label):
        out = defaultdict(dict)
        for r in rows:
            if r["label"] == label:
                out[r["group"]][int(r["layer"])] = log_S(r, r["group"])
        return out

    base, target = per_layer(base_label), per_layer(target_label)
    mult = {}
    for t in TYPES:
        if t not in base or t not in target:
            continue
        if base[t].keys() == target[t].keys():
            d = [target[t][k] - base[t][k] for k in base[t]]
        else:
            d = [float(np.mean(list(target[t].values()))) - float(np.mean(list(base[t].values())))]
        mult[t] = round(float(math.exp(np.mean(d))), 4)
    return mult


def format_table(rows, labels):
    lines = ["| label | type | fan-in | alpha | nu | omega | max{alpha,nu} | rel dW | rel out change |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label in labels:
        for t, s in by_type(rows, label).items():
            mx = max(v for v in (s["alpha"], s["nu"]) if math.isfinite(v))
            lines.append(f"| {label} | {t} | {s['din']} | {s['alpha']:.3f} | {s['nu']:.3f} | {s['omega']:.3f} | "
                         f"{mx:.3f} | {s['rel_dW']:.4f} | {s['rel_out_change']:.4f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="kodcode", choices=["kodcode", "gsm8k", "numina"])
    ap.add_argument("--pair", action="append", default=[], metavar="LABEL:START_DIR:TRAINED_DIR")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec-from", default=None, help="label whose exponents go into the spec")
    ap.add_argument("--spec-name", default=None)
    ap.add_argument("--write-spec", default=None, help="output JSON for train_grpo.py --alignment_spec")
    ap.add_argument("--base-config", default=None,
                    help="checkpoint dir of the base model (defines the fan-in ratios); default: the START_DIR of --spec-from")
    ap.add_argument("--fit", default=None, metavar="LABEL_A,LABEL_B", help="also print the two-width fitted exponents")
    ap.add_argument("--feature-relative", default=None, metavar="BASE_LABEL,TARGET_LABEL",
                    help="write explicit lr multipliers S(target)/S(base) from the two start checkpoints")
    ap.add_argument("--summary-only", action="store_true", help="no measurement, just summarise --out-csv")
    args = ap.parse_args()

    pairs = []
    for p in args.pair:
        label, init, ckpt = p.split(":", 2)
        pairs.append((label, init, ckpt))
    if pairs and not args.summary_only:
        measure(pairs, args.task, args.out_csv, device=args.device, batch_size=args.batch_size, seed=args.seed)

    rows = read_rows(args.out_csv)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    print(format_table(rows, labels))

    if args.fit:
        a, b = args.fit.split(",")
        fit = fit_across_widths(by_type(rows, a), by_type(rows, b))
        print(f"\nfitted across widths ({a} -> {b}):")
        for t, v in fit.items():
            print(f"  {t:8s} alpha_fit={v['alpha_fit']:.3f}  nu_fit={v['nu_fit']:.3f}")

    if args.write_spec:
        label = args.spec_from or labels[-1]
        summary = by_type(rows, label)
        init = next(r["init"] for r in rows if r["label"] == label)
        base_dir = resolve(args.base_config or init)
        with open(base_dir / "config.json") as f:
            base_cfg = json.load(f)
        exponents = spec_exponents(summary)
        source = {"measured_on": label, "task": args.task, "init": init,
                  "ckpt": next(r["ckpt"] for r in rows if r["label"] == label),
                  "rule": "clip(max{alpha_0, nu}, 0.5, 1), layer mean per matrix type",
                  "alpha": {t: round(s["alpha"], 4) for t, s in summary.items()},
                  "nu": {t: round(s["nu"], 4) for t, s in summary.items() if t != "embed"},
                  "omega": {t: round(s["omega"], 4) for t, s in summary.items() if t != "embed"}}
        extra = {}
        if args.feature_relative:
            b, t = args.feature_relative.split(",")
            extra["lr_multipliers"] = feature_relative_multipliers(rows, b, t, exponents)
            extra["target_hidden_size"] = int(next(r["hidden_size"] for r in rows if r["label"] == t))
            source["feature_relative"] = {
                "base_label": b, "target_label": t,
                "base_init": next(r["init"] for r in rows if r["label"] == b),
                "target_init": next(r["init"] for r in rows if r["label"] == t),
                "rule": "lr = CompleteP base-model lr * S(target)/S(base), S = rms(W0 h0)/(din^a rms(h0))"}
        spec = AlignmentSpec(
            name=args.spec_name or f"measured_{label}",
            exponents=exponents,
            base_fan_in=base_fan_in_from_config(base_cfg),
            source=source,
            **extra,
        )
        spec.save(resolve(args.write_spec))
        print(f"\nwrote {args.write_spec}: exponents {spec.exponents}")
        if spec.lr_multipliers:
            print(f"  lr multipliers vs the base model's CompleteP lr: {spec.lr_multipliers}")


if __name__ == "__main__":
    main()
