"""Model-only snapshots along a training run, for measuring alignment exponents afterwards.

The alignment exponents of Shigida et al. (arXiv 2604.27077) are defined on the change of each
weight since initialisation, dW = W_t - W_0, so measuring them along a run needs the initial
weights and a few intermediate states.  ``--snapshot_steps 0,30,100,...`` on pretrain.py writes
``<output_dir>/snapshots/step<N>.pt`` (fp32 state dict; step 0 = before the first update).
The regular checkpoints are not enough: they are rotated away and never include step 0.
"""

from __future__ import annotations

import os

import torch
from transformers import TrainerCallback


def parse_steps(spec) -> list:
    return sorted({int(x) for x in str(spec).replace(" ", "").split(",") if x != ""})


class SnapshotCallback(TrainerCallback):
    def __init__(self, steps, output_dir: str):
        self.steps = set(parse_steps(steps))
        self.dir = os.path.join(output_dir, "snapshots")

    def _save(self, model, step: int) -> None:
        os.makedirs(self.dir, exist_ok=True)
        path = os.path.join(self.dir, f"step{step}.pt")
        if os.path.exists(path):          # a resumed run does not overwrite what the first segment wrote
            return
        state = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in model.state_dict().items()}
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero and state.global_step == 0 and 0 in self.steps and model is not None:
            self._save(model, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero and state.global_step in self.steps and model is not None:
            self._save(model, state.global_step)
