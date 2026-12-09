"""Practical, measurement-driven hyperparameter scaling.

Self-contained section of the code base for scaling rules that are set from measured
quantities instead of an assumed infinite-width limit:

- ``alignment_lr``       per-layer learning rates from alignment exponents
                         (Shigida, Hanin & Gromov, arXiv 2604.27077)
- ``measure_alignment``  measure those exponents on a (start, trained) checkpoint pair
- ``sweep``              generate / submit the width-transfer test sweeps
- ``analyze_transfer``   compare learning-rate transfer under each rule

The rest of the pipeline reaches this package through one optional argument
(``--alignment_spec`` in ``train_grpo.py``); without it nothing here is imported.
"""
