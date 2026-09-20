import csv
import json
import os

import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

RUNS = {
    512: {
        5e-4: "finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4_512_depth8_baseline",
        1e-3: "finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_GSM8k-Aug_lr1e-3_512_depth8_baseline_lr1e-3",
        3e-3: "finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_GSM8k-Aug_lr3e-3_512_depth8_baseline_lr3e-3",
    },
    1024: {
        5e-4: "finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4_1024_depth8_baseline",
        1e-3: "finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr1e-3_1024_depth8_baseline_lr1e-3",
        3e-3: "finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr3e-3_1024_depth8_baseline_lr3e-3",
    },
}


def load_eval_loss(run_name):
    path = os.path.join(REPO_ROOT, "outputs", run_name, "eval_results.json")
    with open(path) as f:
        return json.load(f)["eval_loss"]


def main():
    rows = []
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {512: "tab:blue", 1024: "tab:orange"}

    for hidden_size, lr_runs in sorted(RUNS.items()):
        lrs = sorted(lr_runs)
        losses = [load_eval_loss(lr_runs[lr]) for lr in lrs]
        for lr, loss in zip(lrs, losses):
            rows.append({"hidden_size": hidden_size, "base_lr": lr, "eval_loss": loss, "run": lr_runs[lr]})
        ax.plot(lrs, losses, marker="o", color=colors[hidden_size], label=f"hidden size {hidden_size}")
        best_i = min(range(len(losses)), key=losses.__getitem__)
        ax.scatter([lrs[best_i]], [losses[best_i]], s=160, facecolors="none",
                   edgecolors=colors[hidden_size], linewidths=2, zorder=3)

    ax.set_xscale("log")
    ax.set_xlabel("Base learning rate")
    ax.set_ylabel("Eval loss")
    ax.set_title("LR transfer: GSM8k-Aug finetune (depth 8, baseline)\ncircled = best LR per model size")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    png_path = os.path.join(OUT_DIR, "lr_transfer_eval_loss.png")
    fig.savefig(png_path, dpi=200)
    print(f"saved {png_path}")

    csv_path = os.path.join(OUT_DIR, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["hidden_size", "base_lr", "eval_loss", "run"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
