"""Per-layer learning rates from alignment exponents.

Shigida, Hanin & Gromov, "Learning Rate Transfer in Normalized Transformers"
(arXiv 2604.27077), derive the width scaling of the maximal stable Adam learning rate
from the alignment exponents of Everett et al. (arXiv 2407.05872):

    eta_hidden ~ d^(-max{alpha_hidden, nu_hidden})
    eta_output <~ d^(-max{alpha_output, nu_output})          (Sec. 3.2 / 4.3)

where, for W in R^{dout x din} with input h and dW = W_t - W_0,

    rms(dW h)  = din^alpha * rms(dW) * rms(h)
    rms(dW dh) = din^nu    * rms(dW) * rms(dh)

alpha = nu = 1 is the full-alignment assumption behind muP / CompleteP (hidden lr ~ 1/d),
1/2 is no alignment, and the paper's recommendation is "mid alignment", 3/4 (Def. 3.2),
together with a token-horizon factor (iteration count)^(-1/3) on the global lr (Sec. 3.3).

What that means for this code base
----------------------------------
CompleteP (``pretrain.build_completep_adamw_param_groups``) is the full-alignment column of
the paper's Table 1: every sum over a width-sized fan-in is assumed to grow like the fan-in.
Going from full alignment to an exponent ``a`` therefore multiplies the learning rate of each
group whose update is summed over a width-dependent fan-in by ``m^(1 - a)``, with ``m`` the
ratio of that fan-in to its value in the base model (the model the learning rate was tuned on):

    hidden matrix   CompleteP lr_base * m^-1          ->  lr_base * m^-a
    unembedding     CompleteP lr_base (logits carry   ->  lr_base * m^(1 - a)
                    a 1/m forward multiplier)

This is exactly the difference between the "CompleteP" and "nuGPT" columns of Table 1 in
function space (hidden: m^-1 -> m^-3/4; output: s_z * eta goes from m^-1/2 to m^-1/4).
Groups without a width-sized sum are left as CompleteP has them: the embedding (one-hot
input), norm gains and biases, and any matrix whose fan-in does not change with the width
(m = 1; in the pre-2026-11-06 checkpoints that is o_proj and down_proj, whose fan-ins are
fixed at 2048 and 8192).  Adam eps and weight decay keep their CompleteP values; the rule is a
pure learning-rate rule, so it can be applied to an existing CompleteP checkpoint.

At the base model every ``m`` is 1, so the rule coincides with CompleteP there: a learning
rate tuned under CompleteP at the base width is the base-width optimum of this rule too.

Feature-relative variant (``lr_multipliers``)
---------------------------------------------
The paper works in a normalized transformer, where every weight row and every hidden state
has unit norm, so "the update changes the features by a fixed fraction" and "the update has
a fixed size" are the same statement.  In an unnormalized checkpoint they are not: weight and
pre-activation scales depend on how the checkpoint was trained (pretraining length, weight
decay), not only on its width.  The paper's desideratum 2 taken literally asks for a
width-independent *relative* feature change per layer,

    rms(dW h) / rms(W h)  =  lr * c * din^a * rms(h) / rms(W h)

so the learning rate that keeps it fixed is proportional to S = rms(W h) / (din^a rms(h)),
measured on the checkpoint itself (no training needed beyond the exponent ``a``).  A spec can
carry the resulting factors ``S(target) / S(base)`` relative to CompleteP's base-model learning
rates as explicit ``lr_multipliers`` per matrix type (including the embedding); they are
written by ``measure_alignment.py --feature-relative`` for one (base, target) checkpoint pair
and replace the ``m^(1 - a)`` factor.  With CompleteP's nominal scales (rms(W h), rms(h)
independent of width) this reduces to the exponent rule above.

Stand-alone parametrization (``standalone: true``)
--------------------------------------------------
The rule above is a learning-rate correction applied to a model that is otherwise CompleteP
(CompleteP's 1/m logit multiplier, weight decay and Adam eps).  With ``standalone`` the spec is
the whole width parametrization and nothing of CompleteP's width scaling is left.  Written
without forward multipliers, for a model of width ``d = m * d0`` (``d0`` = the base width):

    group        init std          Adam lr         CompleteP for comparison
    embedding    s0                lr0             s0, lr0
    hidden       s0 * m^-1/2       lr0 * m^-a_h    s0 * m^-1/2, lr0 * m^-1
    unembedding  s0 * m^-omega     lr0 * m^-a_o    s0 * m^-1,   lr0 * m^-1

i.e. the standard 1/sqrt(fan-in) initialisation of every matrix (omega_output = 1/2: at
initialisation the readout is not aligned with the features, so the logits are order one at
every width, which is nuGPT's s_z ~ sqrt(d)) and per-layer learning rates whose exponents match
the alignment exponents.  Constants at the base width are CompleteP's, so the two
parametrizations are the same model and the same optimizer at ``d0`` and differ only in how
they scale away from it; ``a = omega = 1`` reproduces CompleteP at every width.

The model class is not changed: it keeps CompleteP's 1/m logit multiplier, and the unembedding
weights absorb the difference (Adam is covariant under ``W -> c W, lr -> c lr``).  In the
stored parameters this is

    unembedding  init  s0 * m^(1 - omega)        lr  lr0 * m^(1 - a_o)     (``unembed_init_multiplier``)
    hidden       init  unchanged                 lr  CompleteP * m^(1 - a_h)

Checkpoints therefore load with every existing script.  Two more per-group settings follow the
learning rate so that they keep their meaning:

    weight decay  lr * wd (the decay rate per step) is the same at every width, as under
                  CompleteP: wd = CompleteP wd * m^(a - 1) wherever the lr changed.
    Adam eps      the backpropagated signal is m^(1 - omega) larger than under CompleteP because
                  the readout weights are, so every group except the unembedding gets
                  CompleteP eps * m^(1 - omega).

The paper trains without weight decay and does not discuss eps; both lines are this code
base's translation of "keep the optimizer scale-consistent", not something the paper states.

Two more ingredients of the paper's recipe (Sec. 3.1) can be switched on in a spec:

    lr_constants  item 4, "multiply eta_input, eta_output by additional constant factors tuned on
                  the base model": a width-independent factor per matrix type ("embed", "unembed",
                  or a hidden type), tuned on a small model and carried to every width and stage.
    base_steps    item 1, the token-horizon factor (max_steps / base_steps)^(-1/3) on every group.

Under a standalone spec every factor the rule puts on a learning rate (width, constant, horizon)
is divided out of that group's weight decay, so the decay rate per step lr * wd stays exactly
CompleteP's and the rule changes step sizes only.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

# Matrix types the rule distinguishes (CompleteP "hidden_matrix" modules + the unembedding).
HIDDEN_TYPES = ("q", "k", "v", "o", "gate", "up", "down")
MATRIX_TYPES = HIDDEN_TYPES + ("unembed",)

FULL_ALIGNMENT = 1.0   # muP / CompleteP
MID_ALIGNMENT = 0.75   # Shigida et al., Def. 3.2 (their recommendation)
NO_ALIGNMENT = 0.5
HORIZON_EXPONENT = 1.0 / 3.0   # Shigida et al., Sec. 3.3 / 4.6


def base_fan_in_from_config(config) -> Dict[str, int]:
    """Fan-in of every matrix type in a model, read from its config (dict or PretrainedConfig)."""
    get = config.get if isinstance(config, dict) else lambda k, d=None: getattr(config, k, d)
    hidden = int(get("hidden_size"))
    heads = int(get("num_attention_heads"))
    head_dim = int(get("head_dim", None) or hidden // heads)
    inter = int(get("intermediate_size"))
    return {
        "q": hidden, "k": hidden, "v": hidden, "gate": hidden, "up": hidden,
        "o": heads * head_dim, "down": inter, "unembed": hidden,
    }


@dataclass
class AlignmentSpec:
    """Everything the rule needs, as one JSON-serialisable record.

    exponents       matrix type -> a = max{alpha, nu}; types that are missing use ``default_exponent``.
    base_fan_in     matrix type -> fan-in in the base model (see ``base_fan_in_from_config``).
    horizon_exponent, base_steps
                    global factor (max_steps / base_steps)^(-horizon_exponent); off when
                    ``base_steps`` is None.
    lr_multipliers  optional explicit factors relative to the *base model's* CompleteP learning
                    rate of each matrix type (feature-relative variant, see the module
                    docstring); a type listed here ignores its exponent.  May include "embed".
    target_hidden_size
                    width the explicit multipliers were measured for; training a model of
                    another width with this spec is an error.
    standalone      the spec is the whole width parametrization (see the module docstring):
                    weight decay and Adam eps follow the rule and a from-scratch model gets
                    its unembedding initialised at ``m^(1 - omega_output)`` times CompleteP's.
                    False (default): a learning-rate correction on top of CompleteP.
    omega_output    alignment of the unembedding with the final features at initialisation
                    (1/2 = none, the paper's finding; 1 = CompleteP's convention).  Used only
                    when ``standalone``.
    lr_constants    width-independent learning-rate factors per matrix type (may include
                    "embed"): the paper's tuned eta_input / eta_output multipliers.
    source          free-form provenance (which checkpoints the exponents were measured on, ...).
    """

    name: str
    exponents: Dict[str, float] = field(default_factory=dict)
    base_fan_in: Dict[str, int] = field(default_factory=dict)
    default_exponent: float = FULL_ALIGNMENT
    horizon_exponent: float = HORIZON_EXPONENT
    base_steps: Optional[int] = None
    lr_multipliers: Dict[str, float] = field(default_factory=dict)
    target_hidden_size: Optional[int] = None
    standalone: bool = False
    omega_output: float = NO_ALIGNMENT
    lr_constants: Dict[str, float] = field(default_factory=dict)
    source: Dict = field(default_factory=dict)

    def __post_init__(self):
        unknown = set(self.exponents) - set(MATRIX_TYPES)
        if unknown:
            raise ValueError(f"unknown matrix types in exponents: {sorted(unknown)}")
        for k, a in self.exponents.items():
            if not (0.0 <= float(a) <= 1.0):
                raise ValueError(f"alignment exponent for {k!r} must be in [0, 1], got {a}")
        missing = set(MATRIX_TYPES) - set(self.base_fan_in)
        if missing:
            raise ValueError(f"base_fan_in is missing matrix types: {sorted(missing)}")
        unknown = set(self.lr_multipliers) - set(MATRIX_TYPES) - {"embed"}
        if unknown:
            raise ValueError(f"unknown matrix types in lr_multipliers: {sorted(unknown)}")
        if any(float(v) <= 0 for v in self.lr_multipliers.values()):
            raise ValueError("lr_multipliers must be positive")
        if self.lr_multipliers and self.target_hidden_size is None:
            raise ValueError("explicit lr_multipliers are specific to one target width: set target_hidden_size")
        unknown = set(self.lr_constants) - set(MATRIX_TYPES) - {"embed"}
        if unknown:
            raise ValueError(f"unknown matrix types in lr_constants: {sorted(unknown)}")
        if any(not (float(v) > 0 and math.isfinite(float(v))) for v in self.lr_constants.values()):
            raise ValueError("lr_constants must be positive and finite")
        if not (0.0 <= float(self.omega_output) <= 1.0):
            raise ValueError(f"omega_output must be in [0, 1], got {self.omega_output}")
        if self.standalone and self.lr_multipliers:
            raise ValueError("a standalone parametrization is defined by exponents; explicit lr_multipliers "
                             "belong to the learning-rate correction (standalone: false)")

    def exponent(self, matrix_type: str) -> float:
        return float(self.exponents.get(matrix_type, self.default_exponent))

    # -- construction -------------------------------------------------------------------------

    @classmethod
    def constant(cls, name: str, value: float, base_config, **kw) -> "AlignmentSpec":
        """The same exponent for every hidden matrix and the unembedding (0.75 = the paper's rule)."""
        return cls(name=name, exponents={t: float(value) for t in MATRIX_TYPES},
                   base_fan_in=base_fan_in_from_config(base_config), **kw)

    @classmethod
    def load(cls, path) -> "AlignmentSpec":
        with open(path) as f:
            return cls(**json.load(f))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, sort_keys=True)
            f.write("\n")

    # -- the rule -----------------------------------------------------------------------------

    def width_ratio(self, matrix_type: str, fan_in: int) -> float:
        return float(fan_in) / float(self.base_fan_in[matrix_type])

    def lr_multiplier(self, matrix_type: str, fan_in: int) -> float:
        """Factor applied on top of the CompleteP learning rate of this matrix.

        Exponent rule: m^(1 - a).  Explicit multiplier x (relative to the base model's CompleteP
        learning rate): CompleteP already applies m^-1 to the hidden matrices at the target width,
        so the factor on top of it is x * m; the unembedding and the embedding have a
        width-independent CompleteP learning rate, so there it is x itself.
        """
        if matrix_type in self.lr_multipliers:
            x = float(self.lr_multipliers[matrix_type])
            if matrix_type in HIDDEN_TYPES:
                return x * self.width_ratio(matrix_type, fan_in)
            return x
        if matrix_type == "embed":
            return 1.0
        m = self.width_ratio(matrix_type, fan_in)
        return m ** (FULL_ALIGNMENT - self.exponent(matrix_type))

    def lr_constant(self, matrix_type: Optional[str]) -> float:
        """Tuned width-independent factor of this matrix type (1 when none is set)."""
        return float(self.lr_constants.get(matrix_type, 1.0)) if matrix_type else 1.0

    @property
    def base_hidden_size(self) -> int:
        return int(self.base_fan_in["unembed"])

    def model_width_ratio(self, hidden_size: int) -> float:
        """m = width of the model / width of the base model."""
        return float(hidden_size) / float(self.base_hidden_size)

    def unembed_init_multiplier(self, hidden_size: int) -> float:
        """Factor on CompleteP's unembedding init: m^(1 - omega_output) when standalone, else 1.

        With the model's 1/m logit multiplier this makes the logits at initialisation
        m^(-omega_output) * sqrt(m) = order one for omega_output = 1/2, at every width.
        """
        if not self.standalone:
            return 1.0
        return self.model_width_ratio(hidden_size) ** (1.0 - float(self.omega_output))

    def eps_multiplier(self, hidden_size: int) -> float:
        """Factor on CompleteP's Adam eps of every group except the unembedding (standalone only)."""
        if not self.standalone:
            return 1.0
        return self.model_width_ratio(hidden_size) ** (1.0 - float(self.omega_output))

    def check_model_config(self, config) -> None:
        """A standalone spec must describe the base model the checkpoint's multipliers refer to."""
        if not self.standalone:
            return
        get = config.get if isinstance(config, dict) else lambda k, d=None: getattr(config, k, d)
        heads = int(get("num_attention_heads"))
        head_dim = int(get("head_dim", None) or int(get("hidden_size")) // heads)
        expected = {
            "unembed": int(get("base_hidden_size")), "q": int(get("base_hidden_size")),
            "o": heads * head_dim,
            "down": int(get("base_intermediate_size", None) or get("intermediate_size")),
        }
        wrong = {t: (self.base_fan_in[t], v) for t, v in expected.items() if int(self.base_fan_in[t]) != v}
        if wrong:
            raise ValueError(f"spec {self.name!r} does not match the model's base configuration "
                             f"(matrix type: (spec, model)): {wrong}")

    def horizon_multiplier(self, max_steps: Optional[int]) -> float:
        """Global factor m_data^(-horizon_exponent), m_data = max_steps / base_steps."""
        if not self.base_steps or not max_steps or max_steps <= 0:
            return 1.0
        return (float(max_steps) / float(self.base_steps)) ** (-float(self.horizon_exponent))


def matrix_type_of(group_name: str) -> Optional[str]:
    """Matrix type of a CompleteP param group, None for groups the rule leaves alone.

    Group names come from ``build_completep_adamw_param_groups``:
    ``hidden_matrix:model.layers.3.self_attn.q_proj.linear.weight`` / ``unembedding:lm_head.weight``.
    """
    role, _, param_name = group_name.partition(":")
    if role == "unembedding":
        return "unembed"
    if role == "embedding":
        return "embed"
    if role != "hidden_matrix":
        return None
    for part in reversed(param_name.split(".")):
        if part.endswith("_proj"):
            t = part[: -len("_proj")]
            if t in HIDDEN_TYPES:
                return t
    raise ValueError(f"cannot tell the matrix type of hidden matrix group {group_name!r}")


def apply_alignment_rule(param_groups: List[dict], spec: AlignmentSpec,
                         max_steps: Optional[int] = None) -> List[dict]:
    """Rescale CompleteP param groups in place to the alignment-based rule; returns them.

    Each group gets ``completep_lr`` (what CompleteP would have used) and ``alignment_mult``
    (the factor applied) so the optimizer state documents itself.
    """
    horizon = spec.horizon_multiplier(max_steps)
    eps_mult = 1.0
    if spec.standalone:
        widths = {int(g["params"][0].shape[1]) for g in param_groups
                  if matrix_type_of(g.get("group_name", "")) in ("embed", "unembed")}
        if len(widths) != 1:
            raise ValueError(f"cannot read the model width from the embedding / unembedding groups: {sorted(widths)}")
        eps_mult = spec.eps_multiplier(widths.pop())
    for g in param_groups:
        t = matrix_type_of(g.get("group_name", ""))
        mult = horizon * spec.lr_constant(t)
        if t is not None:
            (param,) = g["params"]
            if spec.target_hidden_size is not None:
                # embedding [V, d] and unembedding [V, d] carry the width in different axes than q/k/v/gate/up
                width = {"embed": param.shape[1], "unembed": param.shape[1], "o": param.shape[0],
                         "down": param.shape[0]}.get(t, param.shape[1])
                if int(width) != int(spec.target_hidden_size):
                    raise ValueError(f"spec {spec.name!r} was measured for hidden size {spec.target_hidden_size}, "
                                     f"but {g['group_name']} has width {int(width)}")
            mult *= spec.lr_multiplier(t, fan_in=param.shape[1])
        g["completep_lr"] = float(g["lr"])
        g["alignment_mult"] = float(mult)
        g["horizon_mult"] = float(horizon)
        g["lr"] = float(g["lr"]) * mult
        if spec.standalone:
            # lr * wd (decay rate per step) as under CompleteP, whatever the factor on the lr is made of
            # (width, tuned constant, horizon); eps follows the gradient scale.
            g["completep_weight_decay"] = float(g.get("weight_decay", 0.0))
            g["weight_decay"] = float(g.get("weight_decay", 0.0)) / mult
            if "eps" in g:
                g["completep_eps"] = float(g["eps"])
                if t != "unembed":
                    g["eps"] = float(g["eps"]) * eps_mult
    return param_groups


def init_unembedding(model, spec: AlignmentSpec) -> float:
    """Rescale a freshly initialised unembedding to the spec's logit scale; returns the factor.

    Only for a model created from scratch under a standalone spec (a trained checkpoint already
    carries its weights).  The draw is CompleteP's, multiplied by ``unembed_init_multiplier``,
    so two arms started from the same seed share their random initialisation.
    """
    spec.check_model_config(model.config)
    factor = spec.unembed_init_multiplier(int(model.config.hidden_size))
    if factor != 1.0:
        model.lm_head.weight.data.mul_(factor)
    return factor


COMPLETEP_SENTINEL = "completep"   # --alignment_spec completep: train a marked checkpoint with CompleteP on purpose


def mark_config(config, spec: AlignmentSpec) -> None:
    """Record the parametrization in the model config so later stages cannot drop it silently."""
    config.alignment_spec_name = spec.name
    config.alignment_standalone = bool(spec.standalone)


def resolve_spec(path: Optional[str], config) -> Optional[AlignmentSpec]:
    """Spec for a training stage, or None for plain CompleteP.

    A checkpoint trained under a standalone spec is marked in its config; training it further
    without a spec would silently switch the optimizer to CompleteP, so that is an error unless
    asked for with ``--alignment_spec completep``.
    """
    marked = bool(getattr(config, "alignment_standalone", False))
    if path and str(path).lower() == COMPLETEP_SENTINEL:
        return None
    if not path:
        if marked:
            raise ValueError(
                f"this checkpoint was trained under the standalone alignment parametrization "
                f"{getattr(config, 'alignment_spec_name', '?')!r}; pass --alignment_spec <json> to keep it "
                f"(or --alignment_spec {COMPLETEP_SENTINEL} to use CompleteP's optimizer on purpose)")
        return None
    spec = AlignmentSpec.load(path)
    spec.check_model_config(config)
    return spec


def build_alignment_adamw_param_groups(model, lr_base: float, wd_base: float, eps_base: float,
                                       spec: AlignmentSpec, max_steps: Optional[int] = None) -> List[dict]:
    """CompleteP param groups with the alignment-based learning rates (drop-in for the CompleteP builder)."""
    from pretrain import build_completep_adamw_param_groups  # local import: keeps this module torch-free

    groups = build_completep_adamw_param_groups(model, lr_base=lr_base, wd_base=wd_base, eps_base=eps_base)
    return apply_alignment_rule(groups, spec, max_steps=max_steps)


def summarize_param_groups(param_groups: Iterable[dict]) -> List[dict]:
    """One row per (role, matrix type): n params, fan-in, lr, multiplier vs CompleteP."""
    rows: Dict[tuple, dict] = {}
    for g in param_groups:
        name = g.get("group_name", "")
        role = name.partition(":")[0]
        t = matrix_type_of(name) if role in ("hidden_matrix", "unembedding", "embedding") else None
        (param,) = g["params"]
        key = (role, t)
        r = rows.setdefault(key, {"role": role, "matrix_type": t, "n_tensors": 0, "n_params": 0,
                                  "fan_in": int(param.shape[1]) if param.ndim == 2 else None,
                                  "lr": set(), "completep_lr": set(), "alignment_mult": set(),
                                  "weight_decay": set(), "eps": set()})
        r["n_tensors"] += 1
        r["n_params"] += int(param.numel())
        r["lr"].add(float(g["lr"]))
        r["completep_lr"].add(float(g.get("completep_lr", g["lr"])))
        r["alignment_mult"].add(float(g.get("alignment_mult", 1.0)))
        r["weight_decay"].add(float(g.get("weight_decay", 0.0)))
        if "eps" in g:
            r["eps"].add(float(g["eps"]))
    out = []
    for r in rows.values():
        if not r["eps"]:
            del r["eps"]
        for k in ("lr", "completep_lr", "alignment_mult", "weight_decay", "eps"):
            if k not in r:
                continue
            vals = sorted(r[k])
            r[k] = vals[0] if len(vals) == 1 else vals
        out.append(r)
    return out


def log_param_groups(param_groups: Iterable[dict], spec: AlignmentSpec, out_path=None) -> List[dict]:
    """Log the per-type learning rates and optionally write them (with the spec) next to the run."""
    rows = summarize_param_groups(param_groups)
    logger.info("Alignment-based learning rates (spec %r):", spec.name)
    for r in rows:
        a = spec.exponent(r["matrix_type"]) if r["matrix_type"] in MATRIX_TYPES else float("nan")
        logger.info("  %-14s %-8s fan_in=%-6s a=%.3f  lr=%s  (CompleteP %s, x%s)", r["role"], r["matrix_type"] or "-",
                    r["fan_in"], a, r["lr"], r["completep_lr"], r["alignment_mult"])
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"spec": asdict(spec), "groups": rows}, f, indent=2)
            f.write("\n")
    return rows


def predicted_shift_octaves(spec: AlignmentSpec, matrix_type: str, fan_in: int) -> float:
    """log2 of the lr multiplier: how far this rule moves a group's lr relative to CompleteP."""
    return math.log2(spec.lr_multiplier(matrix_type, fan_in))
