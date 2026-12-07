from dataclasses import dataclass, field
from typing import Optional, Union

from transformers import TrainingArguments as HFTrainingArguments


@dataclass
class ModelArguments:
    """Arguments for the model."""

    proper_scaling: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Use proper (CompleteP) scaling for the model. When set explicitly, "
                "this is the source of truth and overrides any `proper_scaling` value "
                "in a loaded checkpoint config. None = defer to the checkpoint config "
                "(from_pretrained) or True (from scratch)."
            )
        },
    )
    base_num_hidden_layers: int = field(
        default=1,
        metadata={"help": "Base number of hidden layers for proper scaling."},
    )
    base_hidden_size: int = field(
        default=512,
        metadata={"help": "Base hidden size for proper scaling."},
    )
    base_intermediate_size: Optional[int] = field(
        default=None,
        metadata={"help": "Base intermediate size for CompleteP hidden-matrix scaling."},
    )
    depth_alpha: float = field(
        default=1.0,
        metadata={"help": "Alpha for the depth scaling."},
    )
    output_mult: float = field(
        default=1.0,
        metadata={"help": "Constant CompleteP LM-head output multiplier."},
    )
    template_config: str = field(
        default="meta-llama/Llama-3.2-1B",
        metadata={
            "help": (
                "HF config used as the architecture template for from-scratch custom "
                "llama models (hidden/intermediate/layers/heads/kv-heads/head_dim/rope). "
                "set_* and mlp_ratio are applied on top of it."
            )
        },
    )
    set_hidden_size: int = field(
        default=-1,
        metadata={"help": "Set hidden size for the model."},
    )
    mlp_ratio: float = field(
        default=4.0,
        metadata={
            "help": (
                "intermediate_size / hidden_size for from-scratch models. The MLP width "
                "is derived from the (possibly overridden) hidden size so it scales with "
                "width instead of staying at the template value. Ignored when "
                "set_intermediate_size > 0."
            )
        },
    )
    set_intermediate_size: int = field(
        default=-1,
        metadata={"help": "Explicitly set the MLP intermediate size (overrides mlp_ratio)."},
    )
    set_num_hidden_layers: int = field(
        default=-1,
        metadata={"help": "Set number of hidden layers for the model."},
    )
    set_num_attention_heads: int = field(
        default=-1,
        metadata={"help": "Set number of attention heads for the model."},
    )
    alignment_spec: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to an alignment-exponent spec (JSON, see src/practical/alignment_lr.py) for "
                "pretrain.py / finetune.py. A `standalone` spec replaces CompleteP's width scaling "
                "(learning rate, weight decay, Adam eps, unembedding init of a from-scratch model); "
                "otherwise it rescales the CompleteP learning rates. Unset = CompleteP. "
                "`completep` trains a checkpoint marked as alignment-parametrized with CompleteP's "
                "optimizer on purpose."
            )
        },
    )
    snapshot_steps: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Comma-separated optimizer steps (0 = the initial weights) at which pretrain.py "
                "writes model-only fp32 snapshots to <output_dir>/snapshots/, for measuring "
                "alignment exponents along the run (src/practical/snapshots.py)."
            )
        },
    )


@dataclass
class TrainingArguments(HFTrainingArguments):

    seed: Optional[int] = field(
        default=42,
        metadata={"help": "Seed for training and data shuffling."},
    )

    project_name: Optional[str] = field(
        default="posttraining",
        metadata={"help": "W&B project name."},
    )

    logging_steps: Optional[int] = field(
        default=5,
        metadata={"help": "Log metrics every N steps."},
    )

    disable_tqdm: Optional[bool] = field(
        default=True,
        metadata={"help": "Disable TQDM for cleaner logging."},
    )

    save_safetensors: Optional[bool] = field(
        default=False,
        metadata={"help": "Save model in safetensors format."},
    )

    # -- Model --
    model_name_or_path: str = field(
        default="",
        metadata={"help": "Path or HF hub name of the model config / checkpoint."},
    )

    tokenizer_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Tokenizer path. Defaults to model_name_or_path."},
    )

    from_pretrained: bool = field(
        default=False,
        metadata={"help": "Load pretrained weights. If False, train from scratch with model config."},
    )

    num_hidden_layers: int = field(
        default=-1,
        metadata={"help": "Override num_hidden_layers in config (only used when from_pretrained=False)."},
    )

    # -- Dataset --
    dataset_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a local JSONL file (or directory saved with save_to_disk). "
                "When set, dataset_name is ignored."
            )
        },
    )

    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "HuggingFace dataset identifier."},
    )

    dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name (e.g. 'default')."},
    )

    dataset_split: str = field(
        default="train",
        metadata={"help": "Dataset split to use for training."},
    )

    # -- Data mode --
    data_mode: str = field(
        default="graph",
        metadata={
            "help": (
                "Pretraining data mode. 'graph' (default): question / (optional) "
                "steps / answer examples with the question tokens masked from the "
                "loss, packed varlen (FlashAttention) so documents do not attend "
                "across each other. 'text': plain-text corpora such as "
                "HuggingFaceFW/fineweb-edu — full next-token loss on every token, "
                "documents concatenated and split into contiguous max_seq_length "
                "blocks (classic causal-LM packing). 'text' is also implied "
                "whenever text_column is set."
            )
        },
    )

    # -- Column config --
    text_column: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Column containing plain text to train on (text mode). "
                "Mutually exclusive with question_column / answer_column. "
                "Defaults to 'text' when data_mode='text' and unset."
            )
        },
    )

    question_column: Optional[str] = field(
        default="question",
        metadata={"help": "Column for the question / prompt (used when text_column is None)."},
    )

    answer_column: Optional[str] = field(
        default="answer",
        metadata={"help": "Column for the answer / completion (used when text_column is None)."},
    )

    steps_column: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Column containing a list[str] of reasoning steps. When set, the "
                "training text becomes `<question><sep><step1><sep>...<sep><answer>`, "
                "and the loss is applied to both the steps and the answer tokens "
                "(question tokens remain masked)."
            )
        },
    )

    question_answer_sep: str = field(
        default="##",
        metadata={
            "help": (
                "Separator inserted between question, reasoning steps, and final "
                "answer. Used by pretrain.py to build the SFT target "
                "(`<question><sep><step1><sep>...<sep><answer>`) AND by train_grpo.py "
                "as the answer marker — the GRPO reward compares only the text "
                "after the last `<sep>` in both the gold solution and the model "
                "completion. Defaults to '##'."
            )
        },
    )

    # -- Tokenization / sequence length --
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum packed sequence length fed to the model."},
    )

    max_pack_blocks: int = field(
        default=8,
        metadata={
            "help": (
                "Text mode only: hard cap on the number of max_seq_length blocks "
                "TextPackingCollator emits per micro-batch. Bounds the LM-head / "
                "cross-entropy memory when long documents cluster in a batch "
                "(FineWeb doc lengths are heavy-tailed). Tokens beyond the cap are "
                "dropped and reappear via shuffling. <=0 disables the cap."
            )
        },
    )

    train_tokenized_cache: Optional[str] = field(
        default=None,
        metadata={"help": "Directory to cache tokenized training dataset (Arrow format)."},
    )

    eval_tokenized_cache: Optional[str] = field(
        default=None,
        metadata={"help": "Directory to cache tokenized eval dataset (Arrow format)."},
    )

    # -- Eval --
    eval_holdout_size: int = field(
        default=0,
        metadata={"help": "Number of examples held out for evaluation (0 = no eval)."},
    )

    eval_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a separate JSONL / Arrow eval dataset."},
    )

    num_proc: int = field(
        default=0,
        metadata={"help": "Number of processes for dataset map operations (0 = use cpu_count up to 8)."},
    )

    # -- Finetuning (SFT: math reasoning / WikiSQL text-to-SQL) --
    task: str = field(
        default="auto",
        metadata={
            "help": (
                "SFT / GRPO task, selecting prompt building and answer scoring "
                "(see src/components/tasks). 'auto' derives the task from the "
                "dataset name/path ('wikisql' if it contains 'wikisql', math "
                "otherwise). Explicit names: 'gsm8k' / 'math' / 'numina' "
                "(math reasoning) or 'wikisql' (text-to-SQL). In train_grpo.py "
                "math/graph runs keep the legacy column/sep formatting; the "
                "wikisql task routes prompts and rewards through the Task."
            )
        },
    )

    eval_split: str = field(
        default="test",
        metadata={
            "help": (
                "Hub dataset split used for evaluation in finetune.py when "
                "eval_holdout_size<=0 and no eval_dataset_path is given. Ignored "
                "by pretrain.py."
            )
        },
    )

    use_chat_template: bool = field(
        default=False,
        metadata={
            "help": (
                "finetune.py: format SFT examples (and generation-eval prompts) "
                "with the tokenizer's chat template. When False, use the plain "
                "`Question: {q}\\nAnswer: {a}` template."
            )
        },
    )

    eval_answer_style: str = field(
        default="auto",
        metadata={
            "help": (
                "finetune.py generation-eval answer-extraction style: 'auto' "
                "(pick from dataset_name — '\\boxed{}' for NuminaMath/MATH, "
                "'####'/'###' otherwise), 'gsm8k', or 'boxed'."
            )
        },
    )

    max_new_tokens: int = field(
        default=256,
        metadata={"help": "finetune.py: max new tokens generated during generation-based eval."},
    )

    max_eval_samples: int = field(
        default=-1,
        metadata={"help": "finetune.py: cap generation-eval to this many examples (-1 = all)."},
    )


@dataclass
class GRPOArguments:
    """Arguments specific to the GRPO RL training loop.

    Shared fields such as `model_name_or_path`, `tokenizer_name_or_path`,
    `dataset_path`, `dataset_name`, `dataset_split`, `eval_holdout_size`, and
    `num_proc` live on :class:`TrainingArguments`.
    """

    proper_scaling: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Use proper (CompleteP) scaling for the policy model. When set "
                "explicitly, this is the source of truth and overrides the "
                "`proper_scaling` value in the loaded checkpoint config. "
                "None = defer to the checkpoint config."
            )
        },
    )
    alignment_spec: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to an alignment-exponent spec (JSON, see src/practical/alignment_lr.py). "
                "When set, the CompleteP learning rates of the hidden matrices and the "
                "unembedding are rescaled by (fan-in ratio)^(1 - exponent); unset = CompleteP."
            )
        },
    )

    beta: float = field(
        default=0.0,
        metadata={"help": "Beta for the beta-KL divergence reward."},
    )
    epsilon: float = field(
        default=0.2,
        metadata={"help": "Epsilon for the advantage clipping."},
    )
    epsilon_high: Optional[float] = field(
        default=None,
        metadata={"help": "Optional upper clipping epsilon. If unset, TRL uses epsilon."},
    )

    num_iterations: int = field(
        default=1,
        metadata={"help": "Number of GRPO optimization iterations per rollout batch."},
    )

    scale_rewards: str = field(
        default="group",
        metadata={"help": "Reward scaling strategy: 'group', 'batch', or 'none'."},
    )

    loss_type: str = field(
        default="dapo",
        metadata={"help": "TRL GRPO loss type, e.g. 'dapo', 'grpo', 'bnpo', or 'dr_grpo'."},
    )

    importance_sampling_level: str = field(
        default="token",
        metadata={"help": "Importance sampling level for GRPO: 'token' or 'sequence'."},
    )

    prompt_column: str = field(
        default="question",
        metadata={"help": "Column containing the problem / prompt text."},
    )

    solution_column: str = field(
        default="answer",
        metadata={"help": "Column containing the ground-truth solution."},
    )

    prompt_template_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a JSON file containing prompt templates."},
    )

    prompt_template_key: Optional[str] = field(
        default=None,
        metadata={"help": "Key in the prompt template JSON to use."},
    )

    # -- Generation / sequence lengths --
    max_prompt_length: int = field(
        default=1024,
        metadata={"help": "Maximum prompt sequence length (tokens)."},
    )

    max_completion_length: int = field(
        default=4096,
        metadata={"help": "Maximum completion sequence length (tokens)."},
    )

    num_generations: int = field(
        default=8,
        metadata={"help": "Number of completions to sample per prompt per GRPO rollout."},
    )

    generation_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Batch size for the generation (rollout) phase. Auto-computed if None."},
    )

    temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature for GRPO rollouts."},
    )

    top_p: float = field(
        default=1.0,
        metadata={"help": "Top-p nucleus sampling value for GRPO rollouts."},
    )

    top_k: int = field(
        default=0,
        metadata={"help": "Top-k sampling value for GRPO rollouts; 0 disables top-k filtering."},
    )

    min_p: Optional[float] = field(
        default=None,
        metadata={"help": "Optional min-p sampling value for GRPO rollouts."},
    )

    mask_truncated_completions: bool = field(
        default=False,
        metadata={"help": "Mask completions that hit max_completion_length without EOS."},
    )

    step_reward_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Optional dense reward weight for gold reasoning steps when --steps_column is set. "
                "0.0 keeps final-answer-only reward; values like 0.1-0.3 add partial credit."
            )
        },
    )

    reward_mode: str = field(
        default="auto",
        metadata={
            "help": (
                "Answer-extraction strategy for the GRPO reward. "
                "'auto' picks based on the task / dataset name: 'wikisql' for the "
                "wikisql task (normalized-SQL exact match via components.tasks), "
                "'if' for IF_multi_constraints/IFEval instruction-following data "
                "(fraction of ground_truth constraints satisfied, scored by the "
                "open-instruct IFEval checkers), 'kodcode' for KodCode coding data "
                "(1.0 iff the completion passes the row's pytest test suite), "
                "'\\boxed{}' for NuminaMath/MATH, "
                "'####'/'###' for GSM-8K, 'graph_path' for ProsQA/graph, otherwise "
                "the `question_answer_sep` marker. Use 'marker', 'boxed', 'gsm8k', "
                "'wikisql', 'if', 'kodcode', 'graph', or 'graph_path' to force a specific mode. 'graph_path' "
                "(recommended, hack-resistant) rewards 1.0 only if the completion "
                "is a valid, minimal, hallucination-free proof: a connected chain "
                "of real prompt edges from the subject ending exactly at the "
                "correct option, with no extra statements. The legacy 'graph' mode "
                "only checks the gold phrase appears and the wrong option does "
                "not, which is hackable by enumerating all reachable facts."
            )
        },
    )

    # -- vLLM --
    use_vllm: bool = field(
        default=False,
        metadata={"help": "Use vLLM for rollout generation."},
    )

    vllm_gpu_memory_utilization: float = field(
        default=0.3,
        metadata={"help": "GPU memory fraction for vLLM (only used when use_vllm=True)."},
    )

    vllm_tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "Tensor-parallel size for vLLM (only used when use_vllm=True)."},
    )

    # -- Dataset filtering --
    filter_missing_solution: bool = field(
        default=True,
        metadata={"help": "Drop rows where the solution column is empty."},
    )

    filter_prompt_length: bool = field(
        default=True,
        metadata={"help": "Drop rows whose tokenised prompt exceeds max_prompt_length."},
    )

    # -- Debugging / logging --
    log_samples_every: int = field(
        default=50,
        metadata={
            "help": (
                "Log sample completions to stdout every N reward-function calls "
                "(one call = one rollout batch). 0 = disabled."
            )
        },
    )

    log_samples_n: int = field(
        default=2,
        metadata={"help": "Number of samples to print per logging event."},
    )

