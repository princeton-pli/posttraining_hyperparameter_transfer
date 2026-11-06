#!/usr/bin/env python
"""Weight/activation alignment exponents of GRPO checkpoints.

Implements the alignment exponents of Shigida, Hanin & Gromov, "Learning Rate Transfer in
Normalized Transformers" (arXiv 2604.27077, Def. 3.1), which generalise the log alignment
ratio of Everett et al., "Scaling Exponents Across Parameterizations and Optimizers"
(arXiv 2407.05872, Def. 3.1 / footnote 3), to the weight *update* of RL post-training.

For a weight W in R^{dout x din} with input activation h in R^{din}:

    rms(x) = ||x||_2 / sqrt(numel(x))
    alpha  = log_{din} [ rms(dW h)   / (rms(dW) rms(h))  ]   = 1 + log_{din} ||dW h|| / (||dW||_F ||h||)
    omega  = log_{din} [ rms(W0 dh)  / (rms(W0) rms(dh)) ]
    nu     = log_{din} [ rms(dW dh)  / (rms(dW) rms(dh)) ]
    A      = log_{din} [ rms(W h)    / (rms(W) rms(h))   ]   (Everett's alignment ratio of the full weight)

with dW = W_t - W_0 (W_0 = the SFT checkpoint the GRPO run started from), h_0 / h_t the input
activation of the layer under W_0 / W_t on a FIXED batch of task sequences, dh = h_t - h_0.
alpha = 1/2 means dW and h are unaligned (random-matrix scaling), alpha = 1 means fully aligned.
alpha is computed both with the current activation h_t (`alpha_t`, the main number) and with the
initial activation h_0 (`alpha_0`, the term Everett/Shigida expand).  Norms are pooled over all
non-pad positions of the batch; a per-token mean/std of alpha_t is also recorded.

Embedding: the input is a one-hot vector, so dW h is the row of dE for the token; alpha is
computed with fan_in = vocab and rms(one-hot) = 1/sqrt(V) (so alpha_embed = 1 + log_V
||dE[tok]|| / ||dE||_F, which measures how concentrated the update is on the tokens that occur);
omega / nu are undefined there (dh = 0).

Scalar multipliers (CompleteP forward_scale, output_mult) cancel in every exponent; the raw rms
norms are reported for the bare weight and the recorded `forward_scale` lets you rescale.

Writes one CSV row per (checkpoint, weight matrix) to --out-csv (append; already-done
(run, step) pairs are skipped, so the job is resumable).

Usage:
    python src/probe_grpo_alignment.py --task gsm8k --lrs best --device cuda:0
    python src/probe_grpo_alignment.py --task numina --lrs rest --out-csv results/grpo_alignment/raw/numina_rest.csv
"""

import argparse
import csv
import math
import os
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

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
OUT_DIR = REPO / "results" / "grpo_alignment"
BEST_LR_CSV = REPO / "results" / "grpo_all_tasks" / "best_lr.csv"
WIDTHS = (512, 1024, 2048)
ARMS = ("completep", "baseline")
DATA = {
    "gsm8k": {"path": "/home/ydong/data/gsm8k-aug/test", "n_seqs": 256, "max_len": 512},
    "numina": {"path": "/home/ydong/data/numina-grpo-llama1b", "n_seqs": 128, "max_len": 640},
}
GSM8K_PROMPT = "Question: {problem}\nAnswer:"
MODULE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FIELDS = ["task", "arm", "hidden_size", "lr", "lr_log2", "step", "run", "module", "group", "layer",
          "din", "dout", "forward_scale", "n_tokens",
          "rms_W0", "rms_Wt", "rms_dW", "rel_dW",
          "rms_h0", "rms_ht", "rms_dh",
          "rms_dWht", "rms_dWh0", "rms_W0dh", "rms_dWdh", "rms_Wtht", "rms_W0h0",
          "alpha_t", "alpha_0", "omega", "nu", "A_t", "A_0",
          "alpha_t_tok_mean", "alpha_t_tok_std", "rel_out_change", "rel_in_change", "data"]


# ----------------------------------------------------------------------------- registry

def has_weights(d):
    return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()


def checkpoints(run_dir):
    out = []
    for p in run_dir.glob("checkpoint-*"):
        if p.is_dir() and has_weights(p):
            try:
                out.append((int(p.name.split("-")[1]), p))
            except ValueError:
                pass
    return sorted(out)


def best_lrs():
    """(task, arm, width) -> lr string of the shared-grid LR-sweep optimum (results/grpo_all_tasks/best_lr.csv)."""
    out = {}
    with open(BEST_LR_CSV) as f:
        for r in csv.DictReader(f):
            if r["task"] not in ("gsm8k", "numina"):
                continue
            out[(r["task"], r["parameterization"], int(r["hidden_size"]))] = float(r["best_lr_shared_grid"])
    return out


def lr_string(task, arm, width, lr_value):
    """The lr string used in the run names of this task (matches on float value)."""
    for s in LR_TASKS[task]["lrs"]:
        if math.isclose(float(s), lr_value, rel_tol=1e-6):
            return s
    raise KeyError(f"lr {lr_value} not in the {task} grid")


def sft_init_dir(run_name, lr):
    """The GRPO run name is 'grpo_<SFT dir>_lr<lr>_ng8_...'; recover the SFT dir."""
    assert run_name.startswith("grpo_")
    head = run_name[len("grpo_"):].split(f"_lr{lr}_ng")[0]
    return OUTPUTS / head


def plan(task, arms, widths, lr_mode, lr_list):
    """[(arm, width, lr_str, run_dir, init_dir, [(step, ckpt_dir)...])]."""
    best = best_lrs()
    items = []
    for arm in arms:
        for w in widths:
            grid = list(LR_TASKS[task]["lrs"])
            b = lr_string(task, arm, w, best[(task, arm, w)])
            if lr_mode == "best":
                lrs = [b]
            elif lr_mode == "rest":
                lrs = [s for s in grid if s != b]
            elif lr_mode == "all":
                lrs = grid
            else:
                lrs = lr_list
            for lr in lrs:
                name = LR_TASKS[task]["runs"][arm][w].format(lr=lr)
                run_dir = OUTPUTS / name
                if not run_dir.exists():
                    continue
                cks = checkpoints(run_dir)
                if not cks:
                    continue
                init = sft_init_dir(name, lr)
                if not has_weights(init):
                    print(f"[align] WARNING: no SFT init weights at {init}; skipping {name}", flush=True)
                    continue
                items.append((arm, w, lr, run_dir, init, cks))
    return items


# ----------------------------------------------------------------------------- data

def build_sequences(task, tokenizer, seed=0):
    cfg = DATA[task]
    ds = load_from_disk(cfg["path"])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(cfg["n_seqs"], len(ds)), replace=False)
    seqs = []
    for i in idx:
        r = ds[int(i)]
        if task == "gsm8k":
            prompt = GSM8K_PROMPT.format(problem=r["question"])
            full = f"{prompt} {r['cot']} #### {r['answer']}{tokenizer.eos_token}"
        else:
            prompt = r["prompt"]
            full = f"{prompt}{r['solution']}{tokenizer.eos_token}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        f_ids = tokenizer.encode(full, add_special_tokens=False)[:cfg["max_len"]]
        seqs.append((p_ids, f_ids))
    return seqs


@torch.no_grad()
def sample_sequences(model, tokenizer, seqs, pad_id, device, n_gen, max_new, seed):
    """One T=1 completion per prompt (the GRPO rollout setting) -> [(prompt_ids, full_ids)]."""
    prompts = [p for p, _ in seqs[:n_gen]]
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
    out = []
    for i, p in enumerate(prompts):
        toks = gen[i, L:].tolist()
        if tokenizer.eos_token_id in toks:
            toks = toks[:toks.index(tokenizer.eos_token_id) + 1]
        elif pad_id != tokenizer.eos_token_id:
            toks = [t for t in toks if t != pad_id]
        out.append((p, p + toks))
    return out


def batches(seqs, pad_id, batch_size):
    for b in range(0, len(seqs), batch_size):
        batch = seqs[b:b + batch_size]
        L = max(len(f) for _, f in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.bool)
        for i, (_, f) in enumerate(batch):
            ids[i, :len(f)] = torch.tensor(f)
            mask[i, :len(f)] = True
        yield ids, mask


# ----------------------------------------------------------------------------- model

def load_model(path, device):
    config = AutoConfig.from_pretrained(path)
    config._attn_implementation = "sdpa"
    model = ScaledLlamaForCausalLM.from_pretrained(path, config=config, torch_dtype=torch.float32,
                                                   attn_implementation="sdpa")
    return model.to(device).eval()


def linear_modules(model):
    """name -> module for every hooked projection (ScaledLinear or nn.Linear) plus lm_head."""
    out = {}
    for name, m in model.named_modules():
        if name == "lm_head" or name.split(".")[-1] in MODULE_SUFFIXES:
            out[name] = m
    return out


def weight_of(m):
    return m.weight  # ScaledLinear exposes .weight -> .linear.weight; nn.Linear / CompletePLMHead directly


def group_of(name):
    if name == "lm_head":
        return "unembed", -1
    if name.endswith("embed_tokens"):
        return "embed", -1
    layer = int(name.split(".")[2])
    return name.split(".")[-1].replace("_proj", ""), layer


class Capture:
    """Forward hooks that store the (masked) input of every hooked module for one batch."""

    def __init__(self, modules):
        self.store = {}
        self.mask = None
        self.handles = [m.register_forward_hook(self._hook(name)) for name, m in modules.items()]

    def _hook(self, name):
        def fn(module, inputs, output):
            x = inputs[0]
            self.store[name] = x[self.mask].float() if x.dim() == 3 else x.float()
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


def log_base(x, base):
    return math.log(x) / math.log(base) if x > 0 else float("nan")


class Stats:
    """Pooled sums of squares for one weight matrix."""

    def __init__(self):
        self.s = {k: 0.0 for k in ("ht", "h0", "dh", "dWht", "dWh0", "W0dh", "dWdh", "Wtht", "W0h0")}
        self.n = 0
        self.a_sum = 0.0
        self.a_sq = 0.0

    def add(self, ht, h0, dW, W0, Wt, dW_fro, din, chunk=1024):
        dh = ht - h0
        for c in range(0, ht.shape[0], chunk):
            a, b, d = ht[c:c + chunk], h0[c:c + chunk], dh[c:c + chunk]
            y = a @ dW.T
            self.s["dWht"] += y.pow(2).sum().item()
            # per-token alpha_t: 1 + log_din( ||dW h|| / (||dW||_F ||h||) )
            tok = 1.0 + torch.log(y.norm(dim=1) / (dW_fro * a.norm(dim=1)).clamp_min(1e-30)) / math.log(din)
            tok = tok[torch.isfinite(tok)]
            self.a_sum += tok.sum().item()
            self.a_sq += tok.pow(2).sum().item()
            del y
            self.s["dWh0"] += (b @ dW.T).pow(2).sum().item()
            self.s["W0dh"] += (d @ W0.T).pow(2).sum().item()
            self.s["dWdh"] += (d @ dW.T).pow(2).sum().item()
            self.s["Wtht"] += (a @ Wt.T).pow(2).sum().item()
            self.s["W0h0"] += (b @ W0.T).pow(2).sum().item()
            self.s["ht"] += a.pow(2).sum().item()
            self.s["h0"] += b.pow(2).sum().item()
            self.s["dh"] += d.pow(2).sum().item()
            self.n += a.shape[0]

    def add_embed(self, tok_ids, dE, E0, Et, dE_fro):
        """One-hot input: dW h = dE[tok]; rms(h) = 1/sqrt(V); W h = E[tok]."""
        V = dE.shape[0]
        rows = dE[tok_ids]
        self.s["dWht"] += rows.pow(2).sum().item()
        self.s["dWh0"] = self.s["dWht"]
        self.s["Wtht"] += Et[tok_ids].pow(2).sum().item()
        self.s["W0h0"] += E0[tok_ids].pow(2).sum().item()
        n = tok_ids.shape[0]
        self.s["ht"] += n / V          # ||one-hot||^2 = 1 per token, rms^2 = 1/V ... keep ||h||^2 = 1 per token below
        self.s["h0"] = self.s["ht"]
        tok = 1.0 + torch.log(rows.norm(dim=1) / dE_fro) / math.log(V)
        tok = tok[torch.isfinite(tok)]
        self.a_sum += tok.sum().item()
        self.a_sq += tok.pow(2).sum().item()
        self.n += n

    def finish(self, din, dout, W0, Wt, dW, is_embed=False):
        n = max(self.n, 1)
        s = self.s
        # rms over (tokens x dout) / (tokens x din)
        r = {}
        for k in ("dWht", "dWh0", "W0dh", "dWdh", "Wtht", "W0h0"):
            r[k] = math.sqrt(s[k] / (n * dout))
        if is_embed:
            # ||h||^2 = 1 per token; stored s["ht"] = n / V -> rms(h) = sqrt(1 / V)
            r["ht"] = r["h0"] = math.sqrt(1.0 / din)
            r["dh"] = 0.0
        else:
            for k in ("ht", "h0", "dh"):
                r[k] = math.sqrt(s[k] / (n * din))
        rms_W0, rms_Wt, rms_dW = (x.pow(2).mean().sqrt().item() for x in (W0, Wt, dW))

        def expo(num, a, b):
            return log_base(num / (a * b), din) if a > 0 and b > 0 and num > 0 else float("nan")

        out = {
            "rms_W0": rms_W0, "rms_Wt": rms_Wt, "rms_dW": rms_dW,
            "rel_dW": rms_dW / rms_W0 if rms_W0 > 0 else float("nan"),
            "rms_h0": r["h0"], "rms_ht": r["ht"], "rms_dh": r["dh"],
            "rms_dWht": r["dWht"], "rms_dWh0": r["dWh0"], "rms_W0dh": r["W0dh"], "rms_dWdh": r["dWdh"],
            "rms_Wtht": r["Wtht"], "rms_W0h0": r["W0h0"],
            "alpha_t": expo(r["dWht"], rms_dW, r["ht"]),
            "alpha_0": expo(r["dWh0"], rms_dW, r["h0"]),
            "omega": expo(r["W0dh"], rms_W0, r["dh"]) if not is_embed else float("nan"),
            "nu": expo(r["dWdh"], rms_dW, r["dh"]) if not is_embed else float("nan"),
            "A_t": expo(r["Wtht"], rms_Wt, r["ht"]),
            "A_0": expo(r["W0h0"], rms_W0, r["h0"]),
            "alpha_t_tok_mean": self.a_sum / n,
            "alpha_t_tok_std": math.sqrt(max(self.a_sq / n - (self.a_sum / n) ** 2, 0.0)),
            "rel_out_change": r["dWht"] / r["Wtht"] if r["Wtht"] > 0 else float("nan"),
            "rel_in_change": r["dh"] / r["h0"] if r["h0"] > 0 else float("nan"),
            "n_tokens": self.n,
        }
        return out


@torch.no_grad()
def probe_checkpoint(model0, modelt, seqs, pad_id, device, batch_size):
    """Rows (dicts of FIELDS minus the run identifiers) for every weight matrix."""
    mods0, modst = linear_modules(model0), linear_modules(modelt)
    assert mods0.keys() == modst.keys()
    names = list(modst.keys())
    W0 = {n: weight_of(mods0[n]).detach() for n in names}
    Wt = {n: weight_of(modst[n]).detach() for n in names}
    dW = {n: (Wt[n] - W0[n]) for n in names}
    dW_fro = {n: dW[n].norm().item() for n in names}
    E0, Et = model0.model.embed_tokens.weight.detach(), modelt.model.embed_tokens.weight.detach()
    dE = Et - E0
    dE_fro = dE.norm().item()
    stats = {n: Stats() for n in names}
    stats["model.embed_tokens"] = Stats()
    cap0, capt = Capture(mods0), Capture(modst)
    for ids, mask in batches(seqs, pad_id, batch_size):
        ids, mask = ids.to(device), mask.to(device)
        cap0.mask = capt.mask = mask
        modelt(input_ids=ids, attention_mask=mask.long())
        model0(input_ids=ids, attention_mask=mask.long())
        for n in names:
            din = W0[n].shape[1]
            stats[n].add(capt.store[n], cap0.store[n], dW[n], W0[n], Wt[n], dW_fro[n], din)
        stats["model.embed_tokens"].add_embed(ids[mask], dE, E0, Et, dE_fro)
        capt.store.clear()
        cap0.store.clear()
    cap0.remove()
    capt.remove()
    rows = []
    for n in names + ["model.embed_tokens"]:
        if n == "model.embed_tokens":
            w0, wt, dw = E0, Et, dE
            din, dout = E0.shape[0], E0.shape[1]          # one-hot in R^V -> R^d
            fs = 1.0
            res = stats[n].finish(din, dout, w0, wt, dw, is_embed=True)
        else:
            w0, wt, dw = W0[n], Wt[n], dW[n]
            dout, din = w0.shape
            fs = float(getattr(modst[n], "forward_scale", 1.0))
            res = stats[n].finish(din, dout, w0, wt, dw)
        group, layer = group_of(n)
        rows.append({"module": n, "group": group, "layer": layer, "din": din, "dout": dout,
                     "forward_scale": fs, **res})
    del W0, Wt, dW, dE
    torch.cuda.empty_cache()
    return rows


def done_keys(path):
    keys = set()
    if path.exists():
        with open(path) as f:
            for r in csv.DictReader(f):
                keys.add((r["run"], int(r["step"])))
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(DATA))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS))
    ap.add_argument("--lrs", default="best", help="'best' | 'rest' | 'all' | comma-separated lr strings")
    ap.add_argument("--steps", default="all", help="'all' | 'final' | comma-separated steps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--data", default="gold", choices=["gold", "own"],
                    help="gold: fixed batch of task sequences (default); own: each checkpoint's own T=1 samples")
    ap.add_argument("--n-own", type=int, default=128, help="prompts sampled for --data own")
    ap.add_argument("--max-new", type=int, default=None, help="max new tokens for --data own (256 gsm8k / 512 numina)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    lr_mode = args.lrs if args.lrs in ("best", "rest", "all") else "list"
    lr_list = args.lrs.split(",") if lr_mode == "list" else None
    out_csv = Path(args.out_csv) if args.out_csv else OUT_DIR / "raw" / f"{args.task}_{args.lrs}_{args.data}.csv"
    max_new = args.max_new or {"gsm8k": 256, "numina": 512}[args.task]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_csv)

    items = plan(args.task, args.arms, args.widths, lr_mode, lr_list)
    n_ck = sum(len(c) for *_, c in items)
    print(f"[align] {args.task}: {len(items)} runs, {n_ck} checkpoints, {len(done)} (run, step) already done -> {out_csv}",
          flush=True)
    tokenizer = AutoTokenizer.from_pretrained(items[0][4], use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = build_sequences(args.task, tokenizer, args.seed)
    n_tok = sum(len(f) for _, f in seqs)
    print(f"[align] {len(seqs)} sequences, {n_tok} tokens (mean prompt {np.mean([len(p) for p, _ in seqs]):.0f}, "
          f"mean total {n_tok / len(seqs):.0f})", flush=True)

    write_header = not out_csv.exists() or out_csv.stat().st_size == 0
    f = open(out_csv, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if write_header:
        writer.writeheader()

    cur_init, model0 = None, None
    for arm, width, lr, run_dir, init_dir, cks in items:
        if args.steps == "final":
            cks = cks[-1:]
        elif args.steps != "all":
            want = {int(s) for s in args.steps.split(",")}
            cks = [c for c in cks if c[0] in want]
        cks = [c for c in cks if (run_dir.name, c[0]) not in done]
        if not cks:
            continue
        if init_dir != cur_init:
            del model0
            torch.cuda.empty_cache()
            t0 = time.time()
            model0 = load_model(init_dir, args.device)
            cur_init = init_dir
            print(f"[align] init {init_dir.name} loaded in {time.time() - t0:.0f}s", flush=True)
        for step, ck in cks:
            t0 = time.time()
            modelt = load_model(ck, args.device)
            if args.data == "own":
                cur = sample_sequences(modelt, tokenizer, seqs, pad_id, args.device, args.n_own, max_new, args.seed)
                print(f"[align]   sampled {len(cur)} completions, mean {np.mean([len(f) - len(p) for p, f in cur]):.0f} "
                      f"new tokens, eos {np.mean([f[-1] == tokenizer.eos_token_id for _, f in cur]):.2f}", flush=True)
            else:
                cur = seqs
            rows = probe_checkpoint(model0, modelt, cur, pad_id, args.device, args.batch_size)
            base = {"task": args.task, "arm": arm, "hidden_size": width, "lr": lr,
                    "lr_log2": math.log2(float(lr)), "step": step, "run": run_dir.name, "data": args.data}
            for r in rows:
                writer.writerow({**base, **r})
            f.flush()
            del modelt
            torch.cuda.empty_cache()
            by = {g: [] for g in ("embed", "q", "k", "v", "o", "gate", "up", "down", "unembed")}
            for r in rows:
                by[r["group"]].append(r["alpha_t"])
            summary = " ".join(f"{g}={np.mean(v):.3f}" for g, v in by.items() if v)
            print(f"[align] {arm} {width} lr={float(lr):.3g} step={step} ({time.time() - t0:.0f}s) alpha_t: {summary}",
                  flush=True)
    f.close()
    print("[align] done", flush=True)


if __name__ == "__main__":
    main()
