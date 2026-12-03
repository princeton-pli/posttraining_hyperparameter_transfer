# Hyperparameter Transfer For Reinforcement Learning Post-Training


[![arXiv](https://img.shields.io/badge/arXiv-2612.02728-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.02728)
    
Code for studying how hyperparameters transfer across model size through the whole language-model
pipeline: **pretraining → supervised fine-tuning (SFT) → reinforcement learning (GRPO)**.
Every stage runs under either the standard parameterization or scaled parameterization, and the chosen parameterization is kept from
pretraining through RL.

## Layout

```
src/
  modeling_llama_nov20.py        Llama with optional CompleteP scaling (ScaledLlamaForCausalLM)
  modeling_llama_nov20_vllm.py   inference-only vLLM mirror of the model (use_vllm=True)
  pretrain.py                    stage 1, and the CompleteP AdamW parameter groups
  finetune.py                    stage 2 (SFT) with generation-based evaluation
  train_grpo.py                  stage 3 (GRPO, built on TRL) and the math rewards
  eval_math.py                   answer extraction, generation eval, standalone checkpoint eval
  components/                    arguments, tasks, rewards, instruction-following checkers
scripts/
  run_{pretrain,finetune,grpo}.sh      one run; every option is an environment variable
  submit_{pretrain,finetune,grpo}.sh   submit each run of a YAML config with sbatch, or run it locally
  run_eval_math.sh                     evaluate a checkpoint
  select_best_sft.py                   pick the finished SFT run with the lowest eval loss
  prepare_*.py, prebuild_fineweb_cache.py   data preparation
  config/                              sample configs, prompt templates, FSDP config
  examples/                            sample launch scripts
```

## Setup

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab      # instruction-following checkers only
```

The tokenizer and the architecture template come from `meta-llama/Llama-3.2-1B` (gated on the
Hugging Face Hub; `Llama-3.2-3B` for the 3B model), so request access and log in first. Runs log
to Weights & Biases unless `report_to=none`. The scripts call `python`; set `PYTHON=/path/to/python`
to use another interpreter.

## Data

```bash
# Pretraining: tokenize FineWeb-Edu sample-10BT once
python scripts/prebuild_fineweb_cache.py --cache data/fineweb-edu-sample10BT-llama3.2-1B
# Tasks that need local copies
python scripts/prepare_gsm8k_aug.py --out_dir data/gsm8k-aug
python scripts/prepare_wikisql.py   --out_dir data/wikisql
python scripts/prepare_if_sft.py    --out_dir data/if_sft
```

NuminaMath-CoT, KodCode and the instruction-following RL prompts load straight from the Hub.

| Task | Dataset | SFT target | RL reward |
|---|---|---|---|
| GSM8K | `zen-E/GSM8k-Aug` | steps + `#### answer` | final answer correct |
| NuminaMath | `AI-MO/NuminaMath-CoT` | worked solution | `\boxed{}` answer correct |
| Instruction following | `allenai/IF_multi_constraints_upto5` (SFT: `UniLu/IF_multi_constraints_upto5_SFT`) | verified response | fraction of constraints satisfied |
| KodCode | `KodCode/KodCode-Light-RL-10K`, easy rows | reference solution | passes the row's unit tests |
| WikiSQL | `Salesforce/wikisql` | canonical SQL | normalized exact match |

The `*_tokenized_cache` directories named in the configs are written on first use. Run the first
job of a task on a single GPU, so that parallel ranks do not write the same cache at once.
The KodCode reward executes model-generated code in a subprocess without a sandbox: run it in an
isolated environment.

## Running

**Smoke test** (one GPU, a few minutes, no SLURM or W&B): a tiny model through all three stages.

```bash
./scripts/examples/smoke_test.sh
```

**One stage.** A config lists runs; each key becomes an environment variable of the matching
`run_*.sh`, and `SBATCH_ARGS` is passed to `sbatch`.

```bash
SWEEP_PARAMS_YAML=scripts/config/sample_pretrain.yaml   ./scripts/submit_pretrain.sh
SWEEP_PARAMS_YAML=scripts/config/sample_sft_gsm8k.yaml  ./scripts/submit_finetune.sh
SWEEP_PARAMS_YAML=scripts/config/sample_grpo_gsm8k.yaml ./scripts/submit_grpo.sh
```

Add cluster options with `SBATCH_ARGS_BASE="--account=... --partition=..."`. `LOCAL_RUN=1` runs the
jobs in the current shell instead (set `num_gpus` and `CUDA_VISIBLE_DEVICES`), and a single run
needs no config: `model_name_or_path=... learning_rate=... bash scripts/run_grpo.sh`.

**The full chain**, as SLURM jobs with dependencies (pretrain → SFT sweep → GRPO sweep, each GRPO
job starting from the best finished SFT run):

```bash
SBATCH_COMMON="--account=... --partition=..." ./scripts/examples/launch_chain.sh
```

**3B model**: FSDP pretraining split into auto-resuming sub-24-hour segments.

```bash
SBATCH_COMMON="--account=... --partition=..." ./scripts/examples/launch_pretrain_3b_segments.sh
```

**Evaluate a checkpoint** (GSM8K test set by default): `checkpoint_path=outputs/<run> bash scripts/run_eval_math.sh`

Sample configs (`scripts/config/`): `sample_pretrain.yaml` (width 512, both parameterizations),
`sample_pretrain_3b_fsdp.yaml`, `sample_sft_gsm8k.yaml` and `sample_grpo_gsm8k.yaml`
(learning-rate sweeps), `sample_sft_tasks.yaml` and `sample_grpo_tasks.yaml` (one run for each of
the other four tasks). Comments in each file say what to change for other widths and for the
standard parameterization.

## Parameterization

`proper_scaling=True` selects CompleteP; `False` is a standard Llama. The model starts from the
`Llama-3.2-1B` configuration with `set_hidden_size`, `set_num_hidden_layers` and `mlp_ratio`
applied. With hidden size `d`, base size `d0 = base_hidden_size` (512), depth `L` and
`alpha = depth_alpha` (1), CompleteP changes:

- **Residual branches** are multiplied by `L^-alpha`.
- **Attention logits** are scaled by `1/head_dim` instead of `1/sqrt(head_dim)`.
- **Unembedding** output is multiplied by `d0/d`.
- **Hidden matrices** are initialized with std `0.02 * sqrt(d0_in/d_in)` and trained with learning
  rate `lr * (d0_in/d_in) * L^(alpha-1)` and weight decay `wd * (d_in/d0_in)`, where `d_in` is the
  layer's fan-in.
- **Embeddings, unembedding, norms and biases** keep learning rate `lr` (times `L^(alpha-1)` inside
  the blocks); AdamW's epsilon is rescaled per group.

`learning_rate` is therefore the base rate at width `d0`. The same parameter groups
(`build_completep_adamw_param_groups` in `src/pretrain.py`) are used in all three stages.
Input and output embeddings are untied in both parameterizations.

## Third-party code

- `src/modeling_llama_nov20.py` is adapted from the Llama implementation in Hugging Face
  Transformers (Apache-2.0).
- `src/components/if_eval/` is vendored from
  [allenai/open-instruct](https://github.com/allenai/open-instruct) (Apache-2.0), which builds on
  Google Research's IFEval checkers.
