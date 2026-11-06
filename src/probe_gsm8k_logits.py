#!/usr/bin/env python
"""Pre-softmax logit statistics of matched CompleteP / baseline GSM8k checkpoints.

For each width (512 / 1024 / 2048) and arm (CompleteP = proper_scaling, baseline =
standard parameterization) the probe loads the checkpoints of one training chain
  pretrain -> GSM8k-Aug SFT -> GRPO (mu=1 LR-sweep optimum, last 3 checkpoints)
                            -> GRPO (mu=4 clip sweep, eps 2^-4 final; eps 1.0 last 3 checkpoints)
and runs the SAME GSM8k-Aug test sequences through every model, teacher-forced on
"Question: {q}\\nAnswer: {cot} #### {answer}<eos>" (the SFT/GRPO prompt format), and
also lets each model sample its own completions at temperature 1 (the GRPO rollout
setting).  At every scored position the final-layer logits z (the lm_head output,
including the CompleteP output multiplier base_width / width, i.e. exactly what the
softmax sees) are summarised in float32:

  mean_z / std_z / max_z / min_z over the vocabulary, the z-score of the max,
  logsumexp, top-1 log-prob and prob, top-1 minus top-2 margin, softmax entropy,
  the L2 norm of z, and the NLL of the actual next token.

Per model the probe also records the lm_head weight norms, the final hidden-state RMS
(input of the lm_head), and the CompleteP forward_scale, so a change in the logits
can be attributed to the head weights, the residual stream, or the multiplier.

Writes results/gsm8k_logit_probe/logit_stats.csv (one row per model x condition),
quantiles.csv (pooled logit-value quantiles) and prints a compact table.

Usage:
    python src/probe_gsm8k_logits.py                      # everything (~1h of model loads)
    python src/probe_gsm8k_logits.py --widths 512 --n-seqs 64 --n-gen 16
    python src/probe_gsm8k_logits.py --stages pretrain sft grpo_mu1
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modeling_llama_nov20 import ScaledLlamaForCausalLM  # noqa: E402
from plot_grpo_task_lr_transfer import TASKS as LR_TASKS  # noqa: E402
from plot_grpo_clip_transfer import TASKS as CLIP_TASKS, run_name as clip_run_name  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
OUT_DIR = REPO / "results" / "gsm8k_logit_probe"
TEST_PATH = "/home/ydong/data/gsm8k-aug/test"
PROMPT = "Question: {problem}\nAnswer:"
WIDTHS = (512, 1024, 2048)
ARMS = ("completep", "baseline")

_CP = {512: "pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3",
       1024: "pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3",
       2048: "pretrain_llama_lr1e-3_2048_depth8_200k_fineweb_wd_lr1e-3"}
_SP = {512: "pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4",
       1024: "pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4",
       2048: "pretrain_llama_lr5e-4_2048_depth8_baseline_38601steps_fineweb_lr5e-4"}
PRETRAIN = {("completep", w): _CP[w] for w in WIDTHS} | {("baseline", w): _SP[w] for w in WIDTHS}
SFT = {
    ("completep", 512): f"finetune_{_CP[512]}_GSM8k-Aug_lr3e-3_512_depth8_3000steps_lr3e-3",
    ("completep", 1024): f"finetune_{_CP[1024]}_GSM8k-Aug_lr3e-3_1024_depth8_3000steps_lr3e-3",
    ("completep", 2048): f"finetune_{_CP[2048]}_GSM8k-Aug_lr3e-3_2048_depth8_3000steps_lr3e-3",
    ("baseline", 512): f"finetune_{_SP[512]}_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3",
    ("baseline", 1024): f"finetune_{_SP[1024]}_GSM8k-Aug_lr5e-4_1024_depth8_baseline",
    ("baseline", 2048): f"finetune_{_SP[2048]}_GSM8k-Aug_lr5e-4_2048_depth8_baseline",
}
GRPO_MU1_LR = CLIP_TASKS["gsm8k"]["lr"]      # per-width LR-sweep optimum, shared by both GRPO stages
CLIP_EPS_FINAL = "0.0625"                     # mu=4, clipped (2^-4): final weights only
CLIP_EPS_TRAJ = "1.0"                         # mu=4, near-unclipped: last 3 checkpoints


def has_weights(d):
    return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()


def checkpoints(run_dir):
    """(step, dir) for every checkpoint-N under run_dir that holds weights, ascending."""
    out = []
    for p in run_dir.glob("checkpoint-*"):
        if p.is_dir() and has_weights(p):
            try:
                out.append((int(p.name.split("-")[1]), p))
            except ValueError:
                pass
    return sorted(out)


def latest_weights(run_dir):
    """Top-level weights if present, else the highest checkpoint."""
    if has_weights(run_dir):
        return run_dir
    ck = checkpoints(run_dir)
    return ck[-1][1] if ck else None


def model_list(arm, width, stages):
    """[(stage, step, path)] for one chain."""
    items = []
    if "pretrain" in stages:
        d = latest_weights(OUTPUTS / PRETRAIN[(arm, width)])
        items.append(("pretrain", 0, d))
    if "sft" in stages:
        items.append(("sft", 0, latest_weights(OUTPUTS / SFT[(arm, width)])))
    lr = GRPO_MU1_LR[arm][width]
    if "grpo_mu1" in stages:
        run = OUTPUTS / LR_TASKS["gsm8k"]["runs"][arm][width].format(lr=lr)
        for step, d in checkpoints(run):
            items.append(("grpo_mu1", step, d))
    if "grpo_mu4_clipped" in stages:
        run = OUTPUTS / clip_run_name(CLIP_TASKS["gsm8k"], arm, width, CLIP_EPS_FINAL)
        d = latest_weights(run)
        if d is not None:
            items.append(("grpo_mu4_eps2^-4", max((s for s, _ in checkpoints(run)), default=0), d))
    if "grpo_mu4_unclipped" in stages:
        run = OUTPUTS / clip_run_name(CLIP_TASKS["gsm8k"], arm, width, CLIP_EPS_TRAJ)
        for step, d in checkpoints(run):
            items.append(("grpo_mu4_eps1", step, d))
    return [(s, st, d) for s, st, d in items if d is not None]


def load_model(path, device):
    config = AutoConfig.from_pretrained(path)
    config._attn_implementation = "sdpa"
    model = ScaledLlamaForCausalLM.from_pretrained(path, config=config, torch_dtype=torch.float32,
                                                   attn_implementation="sdpa")
    model.to(device).eval()
    return model


def build_sequences(tokenizer, n_seqs, seed=0):
    ds = load_from_disk(TEST_PATH)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_seqs, len(ds)), replace=False)
    seqs = []
    for i in idx:
        r = ds[int(i)]
        prompt_text = PROMPT.format(problem=r["question"])
        target = f"{r['cot']} #### {r['answer']}"
        full = f"{prompt_text} {target}{tokenizer.eos_token}"
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        f_ids = tokenizer.encode(full, add_special_tokens=False)
        seqs.append((p_ids, f_ids))
    return seqs


class Accum:
    """Running means (and a few percentiles) of per-position logit statistics."""
    KEYS = ["mean_z", "std_z", "max_z", "min_z", "range_z", "zscore_max", "lse", "top1_logp", "top1_p",
            "margin12", "entropy", "norm_z", "nll"]

    def __init__(self):
        self.vals = {k: [] for k in self.KEYS}
        self.pool = []     # random subsample of raw logit values for quantiles

    @torch.no_grad()
    def add(self, z, next_ids, rng):
        """z: (n, V) float32 logits at scored positions; next_ids: (n,) actual next tokens."""
        z = z.float()
        mean = z.mean(-1)
        std = z.std(-1)
        top2 = torch.topk(z, 2, dim=-1).values
        zmax, zmin = top2[:, 0], z.min(-1).values
        lse = torch.logsumexp(z, -1)
        logp = z - lse[:, None]
        p = logp.exp()
        ent = -(p * logp).sum(-1)
        nll = -logp.gather(1, next_ids[:, None]).squeeze(1)
        rows = {
            "mean_z": mean, "std_z": std, "max_z": zmax, "min_z": zmin, "range_z": zmax - zmin,
            "zscore_max": (zmax - mean) / std, "lse": lse, "top1_logp": zmax - lse, "top1_p": (zmax - lse).exp(),
            "margin12": top2[:, 0] - top2[:, 1], "entropy": ent, "norm_z": z.norm(dim=-1), "nll": nll,
        }
        for k, v in rows.items():
            self.vals[k].append(v.cpu())
        # pooled raw values: 256 random vocab entries per position
        cols = torch.as_tensor(rng.integers(0, z.shape[1], size=(z.shape[0], 256)), device=z.device)
        self.pool.append(z.gather(1, cols).flatten().cpu())

    def summary(self):
        out = {}
        for k, v in self.vals.items():
            if not v:
                continue
            x = torch.cat(v)
            out[k] = x.mean().item()
            if k in ("max_z", "range_z", "std_z", "top1_p", "entropy", "norm_z"):
                out[f"{k}_p95"] = x.quantile(0.95).item()
        out["n_positions"] = int(sum(len(v) for v in self.vals["max_z"]))
        return out

    def quantiles(self):
        x = torch.cat(self.pool).numpy()
        qs = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
        return {f"q{q:g}": float(np.quantile(x, q)) for q in qs} | {"min": float(x.min()), "max": float(x.max())}


@torch.no_grad()
def score_teacher_forced(model, seqs, pad_id, device, batch_size, rng):
    comp, prm = Accum(), Accum()
    for b in range(0, len(seqs), batch_size):
        batch = seqs[b:b + batch_size]
        L = max(len(f) for _, f in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (_, f) in enumerate(batch):
            ids[i, :len(f)] = torch.tensor(f)
            mask[i, :len(f)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
        for i, (p, f) in enumerate(batch):
            # position t predicts token t+1; completion tokens are f[len(p):]
            z_c = logits[i, len(p) - 1:len(f) - 1]
            nxt_c = torch.tensor(f[len(p):], device=device)
            comp.add(z_c, nxt_c, rng)
            z_p = logits[i, :len(p) - 1]
            nxt_p = torch.tensor(f[1:len(p)], device=device)
            prm.add(z_p, nxt_p, rng)
    return comp, prm


@torch.no_grad()
def score_own_samples(model, tokenizer, seqs, pad_id, device, n_gen, max_new, rng, seed):
    """Sample one completion per prompt at T=1 (GRPO rollout setting), then score the
    logits at the sampled positions with a teacher-forced pass over the sampled text."""
    acc = Accum()
    prompts = [p for p, _ in seqs[:n_gen]]
    tokenizer.padding_side = "left"
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        mask[i, L - len(p):] = 1
    torch.manual_seed(seed)
    gen = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=True,
                         temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=max_new,
                         pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id)
    new = gen[:, L:]
    lengths = []
    full = []
    for i, p in enumerate(prompts):
        toks = new[i].tolist()
        if tokenizer.eos_token_id in toks:
            toks = toks[:toks.index(tokenizer.eos_token_id) + 1]
        toks = [t for t in toks if t != pad_id] if pad_id != tokenizer.eos_token_id else toks
        lengths.append(len(toks))
        full.append((p, p + toks))
    comp, _ = score_teacher_forced(model, full, pad_id, device, 16, rng)
    s = comp.summary()
    s["gen_len_mean"] = float(np.mean(lengths))
    s["gen_eos_frac"] = float(np.mean([f[-1] == tokenizer.eos_token_id for _, f in full]))
    return s, comp


def weight_stats(model):
    head = model.lm_head
    W = head.weight.detach().float()
    out = {
        "forward_scale": float(getattr(head, "forward_scale", 1.0)),
        "head_w_fro": W.norm().item(),
        "head_w_row_rms": W.norm(dim=1).mean().item(),       # per-vocab-row norm
        "head_w_rms": W.pow(2).mean().sqrt().item(),
        "embed_w_rms": model.model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item(),
        "final_norm_gain_mean": model.model.norm.weight.detach().float().mean().item(),
    }
    return out


@torch.no_grad()
def hidden_rms(model, seqs, pad_id, device, batch_size=16):
    """RMS of the final hidden state (lm_head input) over completion positions."""
    vals = []
    hook = {}
    h = model.lm_head.register_forward_hook(lambda m, i, o: hook.__setitem__("x", i[0].detach()))
    for b in range(0, len(seqs), batch_size):
        batch = seqs[b:b + batch_size]
        L = max(len(f) for _, f in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (_, f) in enumerate(batch):
            ids[i, :len(f)] = torch.tensor(f)
            mask[i, :len(f)] = 1
        model(input_ids=ids.to(device), attention_mask=mask.to(device))
        x = hook["x"].float()
        for i, (p, f) in enumerate(batch):
            vals.append(x[i, len(p) - 1:len(f) - 1].pow(2).mean(-1).sqrt().cpu())
    h.remove()
    return torch.cat(vals).mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--stages", nargs="+",
                    default=["pretrain", "sft", "grpo_mu1", "grpo_mu4_clipped", "grpo_mu4_unclipped"])
    ap.add_argument("--n-seqs", type=int, default=256, help="test sequences for teacher forcing")
    ap.add_argument("--n-gen", type=int, default=64, help="prompts for own-sample scoring")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(OUTPUTS / SFT[("completep", 512)], use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = build_sequences(tokenizer, args.n_seqs)
    print(f"[probe] {len(seqs)} test sequences; mean prompt {np.mean([len(p) for p, _ in seqs]):.1f} tok, "
          f"mean completion {np.mean([len(f) - len(p) for p, f in seqs]):.1f} tok", flush=True)

    rows, qrows = [], []
    stats_path, q_path = out_dir / "logit_stats.csv", out_dir / "quantiles.csv"
    for width in args.widths:
        for arm in args.arms:
            for stage, step, path in model_list(arm, width, args.stages):
                t0 = time.time()
                try:
                    model = load_model(path, args.device)
                except Exception as exc:  # keep going; report at the end
                    print(f"[probe] FAILED to load {path}: {exc}", flush=True)
                    continue
                rng = np.random.default_rng(0)
                base = {"arm": arm, "hidden_size": width, "stage": stage, "step": step,
                        "path": str(path.relative_to(REPO)), **weight_stats(model)}
                base["hidden_rms_completion"] = hidden_rms(model, seqs, pad_id, args.device)
                comp, prm = score_teacher_forced(model, seqs, pad_id, args.device, args.batch_size, rng)
                own, own_acc = score_own_samples(model, tokenizer, seqs, pad_id, args.device, args.n_gen,
                                                 args.max_new, rng, seed=0)
                tokenizer.padding_side = "right"
                for cond, acc in (("gold_completion", comp), ("prompt", prm)):
                    rows.append({**base, "condition": cond, **acc.summary()})
                    qrows.append({**base, "condition": cond, **acc.quantiles()})
                rows.append({**base, "condition": "own_sample_T1", **own})
                qrows.append({**base, "condition": "own_sample_T1", **own_acc.quantiles()})
                r = rows[-3]
                print(f"[probe] {arm:9s} w{width:5d} {stage:16s} step {step:5d}  "
                      f"max_z {r['max_z']:6.2f}  std_z {r['std_z']:5.2f}  zscore {r['zscore_max']:5.1f}  "
                      f"top1_p {r['top1_p']:.3f}  H {r['entropy']:.3f}  nll {r['nll']:.3f}  "
                      f"| own: max_z {own['max_z']:6.2f} top1_p {own['top1_p']:.3f} len {own['gen_len_mean']:.0f}  "
                      f"| head_rms {base['head_w_rms']:.4f} h_rms {base['hidden_rms_completion']:.2f} "
                      f"scale {base['forward_scale']:.3g}  ({time.time() - t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()
                # write incrementally so partial results survive an interruption
                for p, rs in ((stats_path, rows), (q_path, qrows)):
                    cols = []
                    for rr in rs:
                        for k in rr:
                            if k not in cols:
                                cols.append(k)
                    with open(p, "w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=cols)
                        w.writeheader()
                        w.writerows(rs)
    print(f"[probe] wrote {stats_path} ({len(rows)} rows) and {q_path}")


if __name__ == "__main__":
    main()
