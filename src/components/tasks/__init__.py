"""Task registry for SFT finetuning and generation-based evaluation.

A Task bundles everything dataset-specific about a finetuning run:
  - how to build the prompt text from a raw example (``build_prompt``),
  - how to render that prompt into the exact prefix the model completes
    (``render_prompt`` — shared between training tokenization and eval
    generation so both see the same prefix),
  - how to build the training target / completion (``build_target``),
  - how to obtain the gold answer from a raw example (``gold_answer``),
  - how to extract and normalize a predicted answer from generated text
    (``extract_answer`` / ``normalize_answer``).

finetune.py and eval_math.py select a task with ``get_task`` via the ``--task``
flag ('auto' derives the task from dataset_name). Available tasks:
  - 'gsm8k' / 'math' / 'numina': math reasoning SFT (existing behavior,
    see math_task.MathTask)
  - 'wikisql': text-to-SQL on WikiSQL (see wikisql_task.WikiSQLTask)
  - 'if': instruction following with verifiable constraints
    (see if_task.IFTask; data from scripts/prepare_if_sft.py)
  - 'kodcode': Python coding on KodCode/KodCode-Light-RL-10K
    (see kodcode_task.KodCodeTask; easy-difficulty rows only, generations
    scored by executing the dataset's unit tests)
"""

from typing import Optional


class Task:
    """Interface for dataset-specific prompt building and answer scoring."""

    name = "base"

    # Optional row-level predicate applied to raw datasets before tokenization
    # and before any eval-holdout split (e.g. KodCode keeps only 'easy' rows).
    filter_fn = None

    def build_prompt(self, example: dict) -> str:
        raise NotImplementedError

    def render_prompt(self, prompt: str) -> str:
        """Plain-text prompt prefix; generation starts immediately after it."""
        raise NotImplementedError

    def build_target(self, example: dict) -> str:
        raise NotImplementedError

    def grpo_solution(self, example: dict) -> str:
        """Value stored in the GRPO `solution` column for reward scoring.

        Defaults to the SFT target; tasks whose reward needs something else
        (e.g. KodCode's executable test suite) override this.
        """
        return self.build_target(example)

    def gold_answer(self, example: dict) -> Optional[str]:
        raise NotImplementedError

    def extract_answer(self, text: str) -> Optional[str]:
        raise NotImplementedError

    def normalize_answer(self, s: Optional[str]) -> Optional[str]:
        raise NotImplementedError

    def is_correct(self, pred: Optional[str], gold: Optional[str]) -> bool:
        return (
            gold is not None and pred is not None
            and self.normalize_answer(pred) == self.normalize_answer(gold)
        )


_MATH_TASK_NAMES = ("gsm8k", "math", "numina")


def resolve_task_name(task: Optional[str], dataset_name: Optional[str] = None) -> str:
    """Resolve 'auto' using dataset_name; pass explicit names through."""
    task = (task or "auto").lower()
    if task != "auto":
        return task
    name_lc = (dataset_name or "").lower()
    if "wikisql" in name_lc:
        return "wikisql"
    if "if_multi_constraints" in name_lc or "ifeval" in name_lc:
        return "if"
    if "kodcode" in name_lc:
        return "kodcode"
    return "gsm8k"


def get_task(
    task: Optional[str],
    *,
    dataset_name: Optional[str] = None,
    question_column: str = "question",
    answer_column: str = "answer",
    steps_column: Optional[str] = None,
    eval_answer_style: str = "auto",
) -> Task:
    """Build the Task for ``task`` ('auto' derives from dataset_name).

    The column / eval_answer_style arguments only apply to the math tasks;
    WikiSQL has a fixed schema (question / table / sql.human_readable), and
    KodCode too (question / r1_solution / test / gpt_difficulty).
    """
    name = resolve_task_name(task, dataset_name)
    if name in _MATH_TASK_NAMES:
        from components.tasks.math_task import MathTask
        return MathTask(
            dataset_name=dataset_name,
            question_column=question_column,
            answer_column=answer_column,
            steps_column=steps_column,
            eval_answer_style=eval_answer_style,
        )
    if name == "wikisql":
        from components.tasks.wikisql_task import WikiSQLTask
        return WikiSQLTask()
    if name == "if":
        from components.tasks.if_task import IFTask
        return IFTask()
    if name == "kodcode":
        from components.tasks.kodcode_task import KodCodeTask
        return KodCodeTask()
    raise ValueError(
        f"Unknown task '{name}'. Available: {', '.join(_MATH_TASK_NAMES)}, wikisql, if, kodcode."
    )
