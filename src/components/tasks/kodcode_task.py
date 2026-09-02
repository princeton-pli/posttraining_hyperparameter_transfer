"""KodCode coding SFT task (KodCode/KodCode-Light-RL-10K).

Schema (fixed by the dataset):
  - prompt  : the `question` column, rendered as `Question: {q}\nAnswer:`
              (the same plain template the math tasks use)
  - target  : the `r1_solution` column — DeepSeek-R1 solution code verified
              against the row's unit tests
  - filter  : only rows with `gpt_difficulty == "easy"` are used, for both
              training and evaluation (see Task.filter_fn; applied by
              finetune.prepare_datasets and eval_math.evaluate_task before
              any holdout split, so train/eval stay aligned)
  - scoring : functional correctness — the generated code is written to
              solution.py and the row's pytest-style `test` suite is executed
              against it in a subprocess; a completion is correct iff every
              test passes (mirrors the KodCode RL reward)

For GRPO (train_grpo.py), `grpo_solution` stores the `test` suite in the
prepared dataset's solution column and `make_kodcode_reward` scores rollout
completions by running those tests (in parallel threads, since each score
shells out to a subprocess).
"""

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from eval_math import format_prompt_text

from components.tasks import Task

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

# Minimal runner used when pytest is not installed: runs every test_* function
# in test_solution.py (covers the plain-assert style most KodCode tests use).
_FALLBACK_RUNNER = """
import sys
sys.path.insert(0, ".")
import test_solution
failed = 0
for name in sorted(dir(test_solution)):
    if name.startswith("test_") and callable(getattr(test_solution, name)):
        try:
            getattr(test_solution, name)()
        except Exception:
            failed += 1
sys.exit(1 if failed else 0)
"""

_HAS_PYTEST = importlib.util.find_spec("pytest") is not None


def extract_code(text: str) -> str:
    """Return the last fenced code block if present, else the raw text.

    SFT targets are raw code, so generations usually need no unwrapping; the
    fence handling covers chat-template / markdown-style outputs.
    """
    blocks = _CODE_FENCE_RE.findall(text)
    return (blocks[-1] if blocks else text).strip()


def run_kodcode_tests(solution_code: str, test_code: str, timeout: float = 30.0) -> bool:
    """Execute the row's unit tests against solution_code; True iff all pass.

    `from solution import *` is prepended to the test file because ~11% of the
    (easy) `test` cells assume the solution's names are already in scope
    instead of importing them; it is a no-op for tests that import explicitly.
    """
    with tempfile.TemporaryDirectory(prefix="kodcode_eval_") as tmpdir:
        with open(os.path.join(tmpdir, "solution.py"), "w") as f:
            f.write(solution_code)
        with open(os.path.join(tmpdir, "test_solution.py"), "w") as f:
            f.write(f"from solution import *\n{test_code}")

        if _HAS_PYTEST:
            cmd = [sys.executable, "-m", "pytest", "-q", "-x", "--noconftest",
                   "-p", "no:cacheprovider", "test_solution.py"]
        else:
            cmd = [sys.executable, "-c", _FALLBACK_RUNNER]

        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        try:
            proc = subprocess.run(
                cmd, cwd=tmpdir, env=env, timeout=timeout,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0


class KodCodeTask(Task):

    name = "kodcode"

    def __init__(self, *, difficulty: Optional[str] = "easy", test_timeout: float = 30.0):
        self.test_timeout = test_timeout
        if difficulty:
            self.filter_fn = lambda ex: ex["gpt_difficulty"] == difficulty

    def build_prompt(self, example: dict) -> str:
        return example["question"]

    def render_prompt(self, prompt: str) -> str:
        return format_prompt_text(prompt)

    def build_target(self, example: dict) -> str:
        return example["r1_solution"]

    def grpo_solution(self, example: dict) -> str:
        return example["test"]

    def gold_answer(self, example: dict) -> Optional[str]:
        # "Gold" is the executable test suite the prediction must satisfy.
        return example["test"]

    def extract_answer(self, text: str) -> Optional[str]:
        code = extract_code(text)
        return code if code else None

    def normalize_answer(self, s: Optional[str]) -> Optional[str]:
        return s

    def is_correct(self, pred: Optional[str], gold: Optional[str]) -> bool:
        if not pred or not gold:
            return False
        return run_kodcode_tests(pred, gold, timeout=self.test_timeout)


def _completion_to_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        if isinstance(last, dict):
            return last.get("content", "") or ""
    return ""


def make_kodcode_reward(test_timeout: float = 10.0, max_workers: Optional[int] = None):
    """Build a GRPO reward callable for KodCode data.

    Expects the prepared dataset's `solution` column to hold the row's pytest
    `test` suite (see KodCodeTask.grpo_solution). Reward is 1.0 iff the
    completion's code passes every unit test, else 0.0. Scoring runs in a
    thread pool: each score is a pytest subprocess, so threads overlap the
    subprocess waits and only timeout-hitting completions (e.g. infinite
    loops) cost the full `test_timeout`.
    """
    task = KodCodeTask(test_timeout=test_timeout)
    workers = max_workers or min(16, os.cpu_count() or 1)

    def _score(pred_and_gold):
        pred, gold = pred_and_gold
        return 1.0 if task.is_correct(pred, gold) else 0.0

    def _kodcode_reward(completions, solution, **kwargs):
        preds = [task.extract_answer(_completion_to_text(c)) for c in completions]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_score, zip(preds, solution)))

    _kodcode_reward.__name__ = "kodcode_unit_test_reward"
    return _kodcode_reward
