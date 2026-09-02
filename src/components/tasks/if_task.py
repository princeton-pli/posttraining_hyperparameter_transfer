"""Instruction-following SFT task (verified IF data with constraint specs).

Targets datasets prepared by scripts/prepare_if_sft.py (prompt / response /
ground_truth columns, e.g. UniLu/IF_multi_constraints_upto5_SFT joined with
allenai/IF_multi_constraints_upto5):
  - prompt  : the `prompt` column, rendered as `{prompt}\nResponse:` — the
              exact `if_response` template the GRPO IF runs use for rollouts
              (scripts/config/prompt_templates.json), so the SFT checkpoint
              sees the same prefix the RL stage will prompt it with
  - target  : the `response` column
  - scoring : strict constraint satisfaction — a generation counts as correct
              iff every ground-truth constraint passes under the same
              open-instruct checkers the GRPO reward uses
              (components/if_reward.score_if_response == 1.0)
"""

from typing import Optional

from components.if_reward import score_if_response
from components.tasks import Task


class IFTask(Task):

    name = "if"

    def build_prompt(self, example: dict) -> str:
        return example["prompt"]

    def render_prompt(self, prompt: str) -> str:
        return f"{prompt}\nResponse:"

    def build_target(self, example: dict) -> str:
        return example["response"]

    def gold_answer(self, example: dict) -> Optional[str]:
        gt = example.get("ground_truth")
        return str(gt) if gt is not None else None

    def extract_answer(self, text: str) -> Optional[str]:
        return text

    def normalize_answer(self, s: Optional[str]) -> Optional[str]:
        return s

    def is_correct(self, pred: Optional[str], gold: Optional[str]) -> bool:
        if pred is None or gold is None:
            return False
        return score_if_response(pred, gold) == 1.0
