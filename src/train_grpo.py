import json
import logging
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    set_seed,
)
from trl import GRPOTrainer, GRPOConfig
from trl.rewards import accuracy_reward

from components.arguments import TrainingArguments, GRPOArguments

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default prompt template: matches the qwen_math_prompt used in SFT preprocessing.
QWEN_MATH_PROMPT = "{problem}\nPlease reason step by step, and put your final answer within \\boxed{}."


def _accuracy_reward_plain_text(completions, solution, **kwargs):
    """Wrap TRL's accuracy_reward for non-chat (plain string) completions.

    GRPOTrainer decodes non-conversational completions as plain strings, but
    accuracy_reward expects list[list[dict]] with a 'content' key.
    """
    if completions and isinstance(completions[0], str):
        completions = [[{"role": "assistant", "content": c}] for c in completions]
    return accuracy_reward(completions=completions, solution=solution, **kwargs)


def main():
    parser = HfArgumentParser((TrainingArguments, GRPOArguments))
    training_args, grpo_args = parser.parse_args_into_dataclasses()

    os.makedirs(training_args.output_dir, exist_ok=True)

    # W&B setup: prefer explicit project_name, but don't override a pre-set WANDB_PROJECT.
    project = getattr(training_args, "project_name", None)
    if project and project != "posttraining":
        os.environ["WANDB_PROJECT"] = project
    elif "WANDB_PROJECT" not in os.environ:
        os.environ["WANDB_PROJECT"] = project or "posttraining"
    os.environ["WANDB_DIR"] = training_args.output_dir
    if getattr(training_args, "run_name", None):
        os.environ["WANDB_NAME"] = training_args.run_name

    set_seed(training_args.seed)

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------
    if grpo_args.dataset_path:
        dataset = load_dataset(
            "json",
            data_files=grpo_args.dataset_path,
            split="train",  # load_dataset always wraps local files under "train"
        )
        logger.info(
            "Loaded local dataset from '%s': %d examples",
            grpo_args.dataset_path,
            len(dataset),
        )
    else:
        ds_kwargs = {}
        if grpo_args.dataset_config:
            ds_kwargs["name"] = grpo_args.dataset_config
        dataset = load_dataset(
            grpo_args.dataset_name,
            split=grpo_args.dataset_split,
            **ds_kwargs,
        )
        logger.info("Loaded dataset: %d examples", len(dataset))

    # -------------------------------------------------------------------------
    # Prompt template
    # -------------------------------------------------------------------------
    prompt_col = grpo_args.prompt_column
    solution_col = grpo_args.solution_column

    if grpo_args.prompt_template_path and grpo_args.prompt_template_key:
        with open(grpo_args.prompt_template_path) as f:
            prompt_template = json.load(f)[grpo_args.prompt_template_key]
        logger.info(
            "Loaded prompt template '%s' from %s",
            grpo_args.prompt_template_key,
            grpo_args.prompt_template_path,
        )
    else:
        prompt_template = QWEN_MATH_PROMPT
        logger.info("Using default qwen_math_prompt template")

    # -------------------------------------------------------------------------
    # Tokenizer
    # -------------------------------------------------------------------------
    tokenizer_path = grpo_args.tokenizer_name_or_path or grpo_args.model_name_or_path
    logger.info("Loading tokenizer from: %s", tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    is_chat = hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None
    logger.info("Chat template detected: %s", is_chat)

    # -------------------------------------------------------------------------
    # Dataset preprocessing
    # -------------------------------------------------------------------------
    # GRPOTrainer requires a "prompt" column; accuracy_reward requires "solution".
    def _format_for_grpo(example):
        formatted_prompt = prompt_template.replace("{problem}", example[prompt_col])
        if is_chat:
            prompt = [{"role": "user", "content": formatted_prompt}]
        else:
            if not formatted_prompt.endswith("\n\n"):
                formatted_prompt += "\n\n"
            prompt = formatted_prompt
        return {"prompt": prompt, "solution": example[solution_col]}

    num_proc = grpo_args.num_proc or None
    dataset = dataset.map(_format_for_grpo, remove_columns=dataset.column_names, num_proc=num_proc)

    # Drop examples with empty solutions.
    if grpo_args.filter_missing_solution:
        before = len(dataset)
        dataset = dataset.filter(lambda x: bool(x["solution"]), num_proc=num_proc)
        logger.info("Filtered missing solutions: %d → %d", before, len(dataset))

    # Drop examples whose prompt already exceeds max_prompt_length.
    if grpo_args.filter_prompt_length:
        before = len(dataset)
        max_len = grpo_args.max_prompt_length

        def _prompt_within_limit(example):
            prompt = example["prompt"]
            if isinstance(prompt, list):
                text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
            else:
                text = prompt
            return len(tokenizer.encode(text)) <= max_len

        dataset = dataset.filter(_prompt_within_limit, num_proc=num_proc)
        logger.info("Filtered long prompts: %d → %d", before, len(dataset))

    logger.info(
        "Final dataset: %d examples, columns=%s (is_chat=%s)",
        len(dataset),
        dataset.column_names,
        is_chat,
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model_path = grpo_args.model_name_or_path
    logger.info("Loading model from: %s", model_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if getattr(training_args, "bf16", False) else None,
        attn_implementation="flash_attention_2",
    )

    if getattr(training_args, "bf16", False):
        model.to(torch.bfloat16)

    # FSDP doesn't support 0-D scalar parameters; unsqueeze them to 1-D.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() == 0:
                param.data = param.data.unsqueeze(0)
                logger.info("Unsqueezed scalar param for FSDP: %s", name)

    # -------------------------------------------------------------------------
    # GRPOConfig
    # -------------------------------------------------------------------------
    grpo_config_kwargs = dict(
        output_dir=training_args.output_dir,
        run_name=getattr(training_args, "run_name", None),
        report_to=training_args.report_to,
        max_steps=training_args.max_steps,
        per_device_train_batch_size=training_args.per_device_train_batch_size,
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        learning_rate=training_args.learning_rate,
        logging_steps=training_args.logging_steps,
        max_prompt_length=grpo_args.max_prompt_length,
        max_completion_length=grpo_args.max_completion_length,
        num_generations=grpo_args.num_generations,
        seed=training_args.seed,
        bf16=getattr(training_args, "bf16", False),
        gradient_checkpointing=getattr(training_args, "gradient_checkpointing", False),
        gradient_checkpointing_kwargs=getattr(training_args, "gradient_checkpointing_kwargs", None),
        fsdp=training_args.fsdp,
        fsdp_config=training_args.fsdp_config,
        save_steps=getattr(training_args, "save_steps", 500),
        save_total_limit=getattr(training_args, "save_total_limit", 3),
        use_vllm=grpo_args.use_vllm,
    )

    if grpo_args.generation_batch_size is not None:
        grpo_config_kwargs["generation_batch_size"] = grpo_args.generation_batch_size

    if grpo_args.use_vllm:
        grpo_config_kwargs.update(
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=grpo_args.vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size=grpo_args.vllm_tensor_parallel_size,
        )

    grpo_config = GRPOConfig(**grpo_config_kwargs)

    # -------------------------------------------------------------------------
    # Trainer
    # -------------------------------------------------------------------------
    reward_func = accuracy_reward if is_chat else _accuracy_reward_plain_text

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        train_dataset=dataset,
        args=grpo_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model()

    try:
        import wandb  # type: ignore
    except Exception as e:
        logger.warning("W&B not available; skipping wandb.finish(). (%s)", e)
    else:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
