from dataclasses import dataclass, field
from typing import Optional, Union

from transformers import TrainingArguments as HFTrainingArguments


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


@dataclass
class GRPOArguments:
    """Arguments specific to the GRPO RL training loop."""

    model_name_or_path: str = field(
        default="",
        metadata={"help": "Path to the SFT checkpoint to initialise the policy from."},
    )

    tokenizer_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Tokenizer to load. Defaults to model_name_or_path. "
                "Set to the Instruct variant to obtain a chat template for a base model."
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

    # -- Dataset --
    dataset_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a local JSONL file (or glob/list of files). "
                "When set, dataset_name is ignored and the file is loaded via "
                "load_dataset('json', data_files=dataset_path)."
            )
        },
    )

    dataset_name: str = field(
        default="AI-MO/NuminaMath-CoT",
        metadata={"help": "HuggingFace dataset identifier for RL training."},
    )

    dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name (e.g. 'default')."},
    )

    dataset_split: str = field(
        default="train",
        metadata={"help": "Dataset split to use for RL training."},
    )

    prompt_column: str = field(
        default="problem",
        metadata={"help": "Column containing the problem / prompt text."},
    )

    solution_column: str = field(
        default="solution",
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

    num_proc: int = field(
        default=0,
        metadata={"help": "Number of processes for dataset map operations (0 = main process)."},
    )

    eval_holdout_size: int = field(
        default=0,
        metadata={
            "help": (
                "Number of examples to withhold from the training set for evaluation. "
                "0 disables evaluation. When > 0, eval_strategy defaults to 'steps'."
            )
        },
    )
