"""Instruction-following constraint checkers vendored from allenai/open-instruct.

- instructions.py / instructions_registry.py / instructions_util.py: the
  extended Google-IFEval checker suite (open_instruct/IFEvalG) used by the
  IFEvalVerifier. Ground truths reference these via "instruction_id" keys.
- if_functions.py: the older standalone checker map (open_instruct/if_functions.py)
  used by IFEvalVerifierOld. Ground truths reference these via "func_name".

Sources: https://github.com/allenai/open-instruct (Apache-2.0).
"""
