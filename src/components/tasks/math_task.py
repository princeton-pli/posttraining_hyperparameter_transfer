"""Math reasoning SFT task (GSM-8K / GSM8k-Aug / NuminaMath).

Wraps the original finetune.py math behavior behind the Task interface:
  - prompt   : the question column, rendered as `Question: {q}\\nAnswer:`
  - target   : the answer column; with a steps column (e.g. GSM8k-Aug's `cot`)
               the target becomes `<steps> #### <answer>` so the reasoning
               leads up to a '####'-marked final answer
  - scoring  : answer extraction/normalization from eval_math.select_extractor
               ('####' markers for GSM-8K, `\\boxed{}` for NuminaMath/MATH)
"""

from typing import Optional

from eval_math import format_prompt_text, select_extractor

from components.tasks import Task


class MathTask(Task):

    def __init__(self, *, dataset_name: Optional[str] = None,
                 question_column: str = "question", answer_column: str = "answer",
                 steps_column: Optional[str] = None, eval_answer_style: str = "auto"):
        self.question_column = question_column
        self.answer_column = answer_column
        self.steps_column = steps_column
        self._extract_fn, self._normalize_fn, self.answer_style = select_extractor(
            eval_answer_style, dataset_name)
        self.name = "gsm8k" if self.answer_style == "gsm8k" else "math"

    def build_prompt(self, example: dict) -> str:
        return example[self.question_column]

    def render_prompt(self, prompt: str) -> str:
        return format_prompt_text(prompt)

    def build_target(self, example: dict) -> str:
        answer = example[self.answer_column]
        if self.steps_column:
            steps = example.get(self.steps_column)
            if steps is not None:
                answer = f"{steps} #### {answer}"
        return answer

    def gold_answer(self, example: dict) -> Optional[str]:
        return self._extract_fn(example[self.answer_column])

    def extract_answer(self, text: str) -> Optional[str]:
        return self._extract_fn(text)

    def normalize_answer(self, s: Optional[str]) -> Optional[str]:
        return self._normalize_fn(s)
