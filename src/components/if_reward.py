"""GRPO reward for instruction-following (IF) datasets.

Scores completions against the `ground_truth` column of RLVR IF datasets such
as allenai/IF_multi_constraints_upto5 by calling the constraint checkers
vendored from allenai/open-instruct (see components/if_eval). Mirrors
open-instruct's IFEvalVerifier: the reward is the fraction of constraints the
completion satisfies (1.0 when all pass, 0.0 when none do).

Supported ground-truth formats (per open-instruct):
  1. "[{'instruction_id': [...], 'kwargs': [...]}]" — instruction ids resolved
     through the IFEvalG instruction registry (IFEvalVerifier).
  2. '{"func_name": ..., <args>}' — function names resolved through
     IF_FUNCTIONS_MAP (IFEvalVerifierOld).
"""

from __future__ import annotations

import ast
import json
import logging

from components.if_eval.if_functions import IF_FUNCTIONS_MAP
from components.if_eval.instructions_registry import INSTRUCTION_DICT

logger = logging.getLogger(__name__)

_warned_keys: set[str] = set()


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _warned_keys:
        _warned_keys.add(key)
        logger.warning(msg, *args)


def _completion_to_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        if isinstance(last, dict):
            return last.get("content", "") or ""
    return ""


def _remove_thinking_section(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text


def _parse_ground_truth(gt) -> dict | None:
    """Parse a ground-truth cell into a constraint dict, or None on failure."""
    parsed = gt
    if isinstance(parsed, str):
        try:
            parsed = ast.literal_eval(parsed)
        except (ValueError, SyntaxError):
            try:
                parsed = json.loads(parsed)
            except json.JSONDecodeError:
                return None
    if isinstance(parsed, list):
        if not parsed:
            return None
        parsed = parsed[0]
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _check_instruction_id(instruction_key: str, args: dict | None, answer: str) -> float:
    instruction_cls = INSTRUCTION_DICT.get(instruction_key)
    if instruction_cls is None:
        _warn_once(instruction_key, "Unknown IF instruction_id %r; scoring 0.", instruction_key)
        return 0.0
    args = {k: v for k, v in (args or {}).items() if v is not None}
    try:
        instruction = instruction_cls(instruction_key)
        instruction.build_description(**args)
        return 1.0 if answer.strip() and instruction.check_following(answer) else 0.0
    except Exception as exc:
        _warn_once(
            f"{instruction_key}:{type(exc).__name__}",
            "IF checker %r raised %s; scoring 0. args=%s",
            instruction_key, exc, args,
        )
        return 0.0


def _score_constraints(constraint: dict, answer: str) -> float:
    if "instruction_id" in constraint:
        instruction_keys = constraint.get("instruction_id") or []
        args_list = constraint.get("kwargs") or [None] * len(instruction_keys)
        if not instruction_keys:
            return 0.0
        scores = [
            _check_instruction_id(key, args, answer)
            for key, args in zip(instruction_keys, args_list)
        ]
        return sum(scores) / len(scores)

    if "func_name" in constraint:
        constraint = dict(constraint)
        func_name = constraint.pop("func_name")
        func = IF_FUNCTIONS_MAP.get(func_name)
        if func is None:
            _warn_once(func_name, "Unknown IF func_name %r; scoring 0.", func_name)
            return 0.0
        non_none_args = {k: v for k, v in constraint.items() if v is not None}
        try:
            return float(bool(func(answer, **non_none_args)))
        except Exception as exc:
            _warn_once(
                f"{func_name}:{type(exc).__name__}",
                "IF checker %r raised %s; scoring 0.", func_name, exc,
            )
            return 0.0

    _warn_once("no_dispatch_key", "IF ground truth lacks 'instruction_id'/'func_name': %s", constraint)
    return 0.0


def score_if_response(response_text: str, ground_truth) -> float:
    """Fraction of ground-truth constraints satisfied by `response_text`."""
    constraint = _parse_ground_truth(ground_truth)
    if constraint is None:
        _warn_once("unparseable_gt", "Unparseable IF ground truth: %.200s", str(ground_truth))
        return 0.0
    answer = _remove_thinking_section(response_text)
    if not answer.strip():
        return 0.0
    return _score_constraints(constraint, answer)


def make_if_reward():
    """Build a GRPO reward callable for IF datasets.

    Expects the prepared dataset's `solution` column to hold the raw
    ground_truth string (list of constraint dicts with instruction_id/kwargs).
    """

    def _if_reward(completions, solution, **kwargs):
        return [
            score_if_response(_completion_to_text(comp), gold)
            for gold, comp in zip(solution, completions)
        ]

    _if_reward.__name__ = "if_constraint_reward"
    return _if_reward
