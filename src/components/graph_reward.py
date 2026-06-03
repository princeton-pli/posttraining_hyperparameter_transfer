"""Hack-resistant reward for the ProsQA-style graph reasoning task.

The task: the prompt states a set of edges and asks a binary question.

  Edges come in two forms:
    * universal:  "Every <x> is a <y>."   →  x ─▶ y   (applies to anyone who is an x)
    * instance:   "<Name> is a <x>."      →  Name ─▶ x
  Query:
    * "Is <Name> a <A> or <B>?"           →  exactly one of A, B is reachable.

  A correct proof is a connected chain
        <Name> is a <c0>.            (instance edge Name─▶c0)
        Every <c0> is a <c1>.        (universal edge c0─▶c1)
        ...
        Every <c_{k-1}> is a <c_k>.  (universal edge)
        <Name> is a <c_k>.           (conclusion; c_k must be the correct option)

Why a *path-verifying* reward instead of substring / final-answer matching?

The previous `graph` reward only checked that the gold "<subject> is a <type>"
phrase appeared *somewhere* in the completion (and the wrong option did not).
That is trivially hacked two ways, both observed in training logs:

  1. Enumeration: dump every fact reachable from the subject
     ("Trent is a ji. Trent is a je. Trent is a ad. ...").  The gold phrase is
     guaranteed to appear, so reward = 1 without doing the reasoning.
  2. Lucky final answer: emit a well-formatted 3-line chain whose *intermediate*
     edge is hallucinated but whose final type happens to be correct
     ("Trent is a em. Every em is a um. Trent is a um.") — credited as correct
     even though "em" is not a real edge and the proof is invalid.

This reward instead *verifies the whole proof*:
  - every stated edge must actually exist in the prompt (no hallucination),
  - the statements must chain into a single connected walk from the subject,
  - the walk must end exactly at the correct option,
  - there must be no extra / off-path statements (kills enumeration).

It is deliberately binary (1.0 / 0.0): partial credit is what let the model
hack the step-reward variant (0.4 weight → 0.6 reward for a right-but-unproven
answer). The result is a clean accuracy-style signal with genuine head-room
(the SFT policy gets the full proof right far less often than it gets the bare
final type right), which is what a learning-rate-transfer sweep needs.
"""

from __future__ import annotations

import re

__all__ = ["make_graph_path_reward", "is_valid_graph_proof", "parse_graph_prompt"]


# "Every <x> is a/an <y>" — universal edge. Types are short lowercase tokens.
_UNIVERSAL_RE = re.compile(
    r"\bEvery\s+([A-Za-z][\w-]*)\s+is\s+an?\s+([A-Za-z][\w-]*)",
    re.IGNORECASE,
)
# "<Name> is a/an <x>" — instance edge. Excludes the universal "Every ..." form
# and the interrogative "Is ..." form via the (?!...) guards below.
_INSTANCE_RE = re.compile(
    r"\b(?!Every\b)(?!Is\b)([A-Z][A-Za-z]*)\s+is\s+an?\s+([A-Za-z][\w-]*)",
)
# "Is <Name> a/an <A> or (a/an) <B>?" — the binary query.
_QUERY_RE = re.compile(
    r"\bIs\s+([A-Z][A-Za-z]*)\s+an?\s+([A-Za-z][\w-]*)\s+or\s+(?:an?\s+)?([A-Za-z][\w-]*)",
)

# A single statement inside a completion (period / whitespace already stripped).
_STMT_UNIVERSAL_RE = re.compile(
    r"^Every\s+([A-Za-z][\w-]*)\s+is\s+an?\s+([A-Za-z][\w-]*)$",
    re.IGNORECASE,
)
_STMT_INSTANCE_RE = re.compile(
    r"^([A-Za-z][\w-]*)\s+is\s+an?\s+([A-Za-z][\w-]*)$",
    re.IGNORECASE,
)
# Filler the model sometimes prepends to a conclusion: "So Trent is a ad."
_LEADING_FILLER_RE = re.compile(r"^(?:so|therefore|thus|hence|then)\b[ ,]*", re.IGNORECASE)


def parse_graph_prompt(prompt_text: str):
    """Parse a prompt into (instance_edges, universal_edges, subject, options).

    instance_edges : set[(name_lower, type_lower)]
    universal_edges: set[(src_lower, dst_lower)]
    subject        : lower-cased query subject, or None
    options        : (opt_a_lower, opt_b_lower) or None
    """
    universal = {(m.group(1).lower(), m.group(2).lower()) for m in _UNIVERSAL_RE.finditer(prompt_text)}

    # Strip the query clause before scanning for instance edges so that the
    # interrogative "Is X a A or B" never registers as an instance edge.
    query = _QUERY_RE.search(prompt_text)
    scan_text = prompt_text[: query.start()] if query else prompt_text

    instance = set()
    for m in _INSTANCE_RE.finditer(scan_text):
        instance.add((m.group(1).lower(), m.group(2).lower()))

    subject = query.group(1).lower() if query else None
    options = (query.group(2).lower(), query.group(3).lower()) if query else None
    return instance, universal, subject, options


def _statements(completion_text: str, marker: str) -> list[str]:
    """Split a completion into trimmed, period-stripped statements."""
    if marker and marker in completion_text:
        parts = completion_text.split(marker)
    else:
        # Fall back to sentence splitting when the model does not emit markers.
        parts = re.split(r"[.\n]", completion_text)
    out = []
    for p in parts:
        s = p.strip().strip(".").strip()
        if not s:
            continue
        s = _LEADING_FILLER_RE.sub("", s).strip()
        if s:
            out.append(s)
    return out


def is_valid_graph_proof(
    completion_text: str,
    subject: str,
    gold_type: str,
    instance_edges: set,
    universal_edges: set,
    marker: str = "##",
) -> bool:
    """Return True iff `completion_text` is a valid, minimal, hallucination-free
    proof that `<subject> is a <gold_type>`.

    Rules:
      * the last statement must be the conclusion "<subject> is a <gold_type>",
      * statements before it must form a connected walk that starts at an
        instance edge of the subject and follows real universal edges to
        `gold_type`,
      * every edge used must exist in the prompt,
      * no extra statements are allowed (each one must advance the walk).
    """
    if not subject or not gold_type:
        return False

    stmts = _statements(completion_text, marker)
    if not stmts:
        return False

    # --- conclusion: final statement must assert exactly the gold answer ---
    concl = _STMT_INSTANCE_RE.match(stmts[-1])
    if not concl:
        return False
    concl_subj, concl_type = concl.group(1).lower(), concl.group(2).lower()
    if concl_subj != subject or concl_type != gold_type:
        return False

    derivation = stmts[:-1]

    # Special case: subject is *directly* an instance of the gold type.
    if not derivation:
        return (subject, gold_type) in instance_edges

    # --- derivation: instance edge, then a chain of universal edges ---
    first = _STMT_INSTANCE_RE.match(derivation[0])
    if not first:
        return False
    fsubj, cur = first.group(1).lower(), first.group(2).lower()
    if fsubj != subject or (subject, cur) not in instance_edges:
        return False

    for step in derivation[1:]:
        m = _STMT_UNIVERSAL_RE.match(step)
        if not m:
            return False
        src, dst = m.group(1).lower(), m.group(2).lower()
        if src != cur or (src, dst) not in universal_edges:
            return False
        cur = dst

    # The walk must terminate exactly at the gold type (matches the conclusion).
    return cur == gold_type


# Gold-answer parser: "Noah is a ho." -> ("noah", "ho").
_GOLD_RE = re.compile(r"^(.+?)\s+is\s+an?\s+([A-Za-z][\w-]*)\s*\.?\s*$", re.IGNORECASE)


def _gold_subject_type(answer: str):
    if not isinstance(answer, str):
        return None
    m = _GOLD_RE.match(answer.strip())
    if not m:
        return None
    return m.group(1).strip().lower(), m.group(2).strip().lower()


def _completion_to_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        if isinstance(last, dict):
            return last.get("content", "") or ""
    return ""


def _prompt_to_text(p) -> str:
    if isinstance(p, str):
        return p
    if isinstance(p, list):
        return "\n".join(m.get("content", "") or "" for m in p if isinstance(m, dict))
    return ""


def make_graph_path_reward(marker: str = "##"):
    """Build a TRL-compatible reward function for the graph-proof task.

    Reward is 1.0 iff the completion is a valid, minimal, hallucination-free
    proof of the gold answer (see :func:`is_valid_graph_proof`), else 0.0.

    Needs the prompts (for the edge set); TRL passes them as `prompts=`.
    """

    def _graph_path_reward(completions, solution, prompts=None, **kwargs):
        rewards = []
        for i, (gold, comp) in enumerate(zip(solution, completions)):
            parsed_gold = _gold_subject_type(gold)
            if parsed_gold is None:
                rewards.append(0.0)
                continue
            subject, gold_type = parsed_gold

            prompt_text = _prompt_to_text(prompts[i]) if (prompts is not None and i < len(prompts)) else ""
            inst, univ, q_subject, options = parse_graph_prompt(prompt_text)
            # Prefer the subject named in the prompt query when available; it
            # is authoritative and avoids mis-parsing multi-word gold subjects.
            subj = q_subject or subject

            valid = is_valid_graph_proof(
                _completion_to_text(comp),
                subject=subj,
                gold_type=gold_type,
                instance_edges=inst,
                universal_edges=univ,
                marker=marker,
            )
            rewards.append(1.0 if valid else 0.0)
        return rewards

    _graph_path_reward.__name__ = "graph_path_proof_reward"
    return _graph_path_reward
