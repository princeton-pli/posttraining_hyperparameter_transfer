"""Tests for the alignment-based learning-rate rule.  Run: python -m pytest src/practical -q"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from practical.alignment_lr import (  # noqa: E402
    AlignmentSpec, apply_alignment_rule, base_fan_in_from_config, matrix_type_of, summarize_param_groups)

# The pre-2026-11-06 checkpoints: attention inner size 2048 and MLP size 8192 at every width.
BASE_CFG = {"hidden_size": 512, "num_attention_heads": 32, "head_dim": 64, "intermediate_size": 8192}
LR = 1e-4


def completep_groups(width, base=512, attn=2048, inter=8192, vocab=100):
    """Param groups shaped and named like build_completep_adamw_param_groups' output, with its learning rates."""
    def g(name, shape, lr):
        return {"params": [torch.nn.Parameter(torch.zeros(*shape))], "lr": lr, "weight_decay": 0.0,
                "eps": 1e-8, "group_name": name}

    m = width / base
    p = "hidden_matrix:model.layers.0."
    return [
        g(p + "self_attn.q_proj.linear.weight", (attn, width), LR / m),
        g(p + "self_attn.k_proj.linear.weight", (attn // 4, width), LR / m),
        g(p + "self_attn.v_proj.linear.weight", (attn // 4, width), LR / m),
        g(p + "self_attn.o_proj.linear.weight", (width, attn), LR / (attn / base)),
        g(p + "mlp.gate_proj.linear.weight", (inter, width), LR / m),
        g(p + "mlp.up_proj.linear.weight", (inter, width), LR / m),
        g(p + "mlp.down_proj.linear.weight", (width, inter), LR),
        g("unembedding:lm_head.weight", (vocab, width), LR),
        g("embedding:model.embed_tokens.weight", (vocab, width), LR),
        g("block_rmsnorm:model.layers.0.input_layernorm.weight", (width,), LR),
        g("final_rmsnorm:model.norm.weight", (width,), LR),
    ]


def lrs(groups):
    return {g["group_name"].split(":")[1].split(".")[-3 if "proj" in g["group_name"] else -2]: g["lr"] for g in groups}


def test_matrix_types():
    names = [g["group_name"] for g in completep_groups(512)]
    assert [matrix_type_of(n) for n in names] == ["q", "k", "v", "o", "gate", "up", "down", "unembed", "embed",
                                                  None, None]


def test_base_width_is_completep():
    spec = AlignmentSpec.constant("mid", 0.75, BASE_CFG)
    before = [g["lr"] for g in completep_groups(512)]
    after = [g["lr"] for g in apply_alignment_rule(completep_groups(512), spec)]
    assert after == pytest.approx(before)


def test_full_alignment_is_completep():
    spec = AlignmentSpec.constant("full", 1.0, BASE_CFG)
    before = [g["lr"] for g in completep_groups(2048)]
    after = [g["lr"] for g in apply_alignment_rule(completep_groups(2048), spec)]
    assert after == pytest.approx(before)


def test_mid_alignment_at_four_times_the_width():
    spec = AlignmentSpec.constant("mid", 0.75, BASE_CFG)
    out = lrs(apply_alignment_rule(completep_groups(2048), spec))
    for t in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
        assert out[t] == pytest.approx(LR * 4 ** -0.75)          # eta_hidden = eta_base m^-3/4
    assert out["lm_head"] == pytest.approx(LR * 4 ** 0.25)        # CompleteP's 1/m logit multiplier stays
    assert out["o_proj"] == pytest.approx(LR / 4)                 # fan-in 2048 at every width: unchanged
    assert out["down_proj"] == pytest.approx(LR)                  # fan-in 8192 at every width: unchanged
    assert out["embed_tokens"] == pytest.approx(LR)
    assert out["input_layernorm"] == pytest.approx(LR) and out["norm"] == pytest.approx(LR)


def test_per_type_exponents():
    spec = AlignmentSpec(name="m", exponents={"q": 0.5, "unembed": 0.6}, base_fan_in=base_fan_in_from_config(BASE_CFG))
    out = lrs(apply_alignment_rule(completep_groups(2048), spec))
    assert out["q_proj"] == pytest.approx(LR * 4 ** -0.5)
    assert out["v_proj"] == pytest.approx(LR / 4)                 # not listed -> default exponent 1 = CompleteP
    assert out["lm_head"] == pytest.approx(LR * 4 ** 0.4)


def test_scaling_fan_ins_follow_their_own_ratio():
    # A model whose attention and MLP sizes scale with the width (post-2026-11-06 checkpoints).
    base = {"hidden_size": 512, "num_attention_heads": 8, "intermediate_size": 2048}
    spec = AlignmentSpec.constant("mid", 0.75, base)
    groups = completep_groups(1024, attn=1024, inter=4096)
    groups[3]["lr"] = LR / 2      # o_proj: CompleteP 1/m with fan-in 1024 vs base 512
    groups[6]["lr"] = LR / 2      # down_proj: fan-in 4096 vs base 2048
    out = lrs(apply_alignment_rule(groups, spec))
    assert out["o_proj"] == pytest.approx(LR * 2 ** -0.75)
    assert out["down_proj"] == pytest.approx(LR * 2 ** -0.75)


def test_explicit_multipliers_are_relative_to_the_base_model():
    spec = AlignmentSpec(name="fr", base_fan_in=base_fan_in_from_config(BASE_CFG), target_hidden_size=2048,
                         lr_multipliers={"q": 0.5, "o": 1.5, "down": 2.0, "unembed": 1.6, "embed": 2.0})
    out = lrs(apply_alignment_rule(completep_groups(2048), spec))
    assert out["q_proj"] == pytest.approx(0.5 * LR)               # base-model CompleteP lr of q is LR
    assert out["o_proj"] == pytest.approx(1.5 * LR / 4)           # ... of o is LR / 4
    assert out["down_proj"] == pytest.approx(2.0 * LR)
    assert out["lm_head"] == pytest.approx(1.6 * LR)
    assert out["embed_tokens"] == pytest.approx(2.0 * LR)
    assert out["v_proj"] == pytest.approx(LR / 4)                 # not listed, exponent default 1
    with pytest.raises(ValueError):
        apply_alignment_rule(completep_groups(1024), spec)        # measured for 2048 only


def test_horizon_factor():
    spec = AlignmentSpec.constant("mid", 1.0, BASE_CFG, base_steps=1000)
    assert spec.horizon_multiplier(8000) == pytest.approx(0.5)    # 8^(-1/3)
    assert spec.horizon_multiplier(1000) == 1.0
    out = apply_alignment_rule(completep_groups(512), spec, max_steps=8000)
    assert all(g["lr"] == pytest.approx(0.5 * g["completep_lr"]) for g in out)
    assert AlignmentSpec.constant("off", 1.0, BASE_CFG).horizon_multiplier(8000) == 1.0


def test_roundtrip_and_validation(tmp_path):
    spec = AlignmentSpec.constant("mid", 0.75, BASE_CFG, source={"note": "x"})
    spec.save(tmp_path / "s.json")
    assert AlignmentSpec.load(tmp_path / "s.json") == spec
    with pytest.raises(ValueError):
        AlignmentSpec(name="bad", exponents={"q": 1.5}, base_fan_in=base_fan_in_from_config(BASE_CFG))
    with pytest.raises(ValueError):
        AlignmentSpec(name="bad", exponents={"w": 0.5}, base_fan_in=base_fan_in_from_config(BASE_CFG))
    with pytest.raises(ValueError):
        AlignmentSpec(name="bad", lr_multipliers={"q": 2.0}, base_fan_in=base_fan_in_from_config(BASE_CFG))


def test_summary_records_the_multiplier():
    spec = AlignmentSpec.constant("mid", 0.75, BASE_CFG)
    rows = {r["matrix_type"]: r for r in summarize_param_groups(apply_alignment_rule(completep_groups(2048), spec))
            if r["matrix_type"]}
    assert rows["q"]["alignment_mult"] == pytest.approx(math.sqrt(2.0))
    assert rows["q"]["completep_lr"] == pytest.approx(LR / 4)
    assert rows["down"]["alignment_mult"] == pytest.approx(1.0)


def test_real_completep_groups():
    """The fake groups above match what the CompleteP builder produces for a real (tiny) scaled model."""
    from transformers import LlamaConfig

    from modeling_llama_nov20 import ScaledLlamaForCausalLM
    from pretrain import build_completep_adamw_param_groups, convert_lm_head_to_completep

    def tiny(width):
        cfg = LlamaConfig(vocab_size=64, hidden_size=width, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
        cfg.proper_scaling, cfg.depth_alpha, cfg.beta0, cfg.attention_scale_exp = True, 1.0, 1.0, 1.0
        cfg.base_hidden_size, cfg.base_num_hidden_layers, cfg.base_intermediate_size = 16, 1, 64
        cfg.output_mult = 1.0
        model = ScaledLlamaForCausalLM(cfg)
        convert_lm_head_to_completep(model)
        return model

    base_model, wide = tiny(16), tiny(64)
    spec = AlignmentSpec.constant("mid", 0.75, base_model.config)
    assert spec.base_fan_in == {"q": 16, "k": 16, "v": 16, "gate": 16, "up": 16, "o": 32, "down": 64, "unembed": 16}

    cp = {g["group_name"]: g["lr"] for g in build_completep_adamw_param_groups(wide, LR, 0.0, 1e-8)}
    al = {g["group_name"]: g["lr"] for g in apply_alignment_rule(
        build_completep_adamw_param_groups(wide, LR, 0.0, 1e-8), spec)}
    depth = wide.config.num_hidden_layers ** (wide.config.depth_alpha - 1.0)
    for name, lr in al.items():
        t = matrix_type_of(name)
        if t in ("q", "k", "v", "gate", "up"):
            assert cp[name] == pytest.approx(LR / 4 * depth) and lr == pytest.approx(LR * 4 ** -0.75 * depth)
        elif t == "unembed":
            assert lr == pytest.approx(LR * 4 ** 0.25)
        else:
            assert lr == pytest.approx(cp[name])

    # at the base width the two rules are the same optimizer
    cp0 = [g["lr"] for g in build_completep_adamw_param_groups(base_model, LR, 0.0, 1e-8)]
    al0 = [g["lr"] for g in apply_alignment_rule(build_completep_adamw_param_groups(base_model, LR, 0.0, 1e-8), spec)]
    assert al0 == pytest.approx(cp0)


# ----------------------------------------------------------------------------------------------------
# Stand-alone parametrization (standalone: true): the spec is the whole width scaling, tested on the real
# model class and the real CompleteP group builder (post-2026-11-06 architecture, MLP = 4 x hidden).
# ----------------------------------------------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

from practical.alignment_lr import init_unembedding, mark_config, resolve_spec  # noqa: E402

MLP4_BASE = {"hidden_size": 512, "num_attention_heads": 32, "head_dim": 64, "intermediate_size": 2048}
WD, EPS = 0.07, 1e-8


def tiny_model(width, vocab=64, layers=2, seed=0):
    """A real ScaledLlamaForCausalLM with the chain's shape rules (32 heads x 64, MLP 4 x width, base 512)."""
    from transformers import LlamaConfig

    from modeling_llama_nov20 import ScaledLlamaForCausalLM

    cfg = LlamaConfig(vocab_size=vocab, hidden_size=width, intermediate_size=4 * width, num_hidden_layers=layers,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, max_position_embeddings=64,
                      tie_word_embeddings=False)
    cfg.proper_scaling, cfg.base_hidden_size, cfg.base_intermediate_size = True, 512, 2048
    cfg.depth_alpha, cfg.beta0, cfg.attention_scale_exp, cfg.output_mult = 1.0, 1.0, 1.0, 1.0
    cfg.base_num_hidden_layers = 1
    torch.manual_seed(seed)
    return ScaledLlamaForCausalLM(cfg)


def real_groups(model):
    from pretrain import build_completep_adamw_param_groups

    return build_completep_adamw_param_groups(model, lr_base=LR, wd_base=WD, eps_base=EPS)


def by_type(groups):
    """matrix type (or role for vectors) -> one representative group."""
    out = {}
    for g in groups:
        t = matrix_type_of(g["group_name"]) or g["group_name"].split(":")[0]
        out.setdefault(t, g)
    return out


def standalone_spec(a=0.75, omega=0.5):
    return AlignmentSpec.constant("s", a, MLP4_BASE, standalone=True, omega_output=omega)


def test_standalone_equals_completep_at_base_width():
    model = tiny_model(512)
    ref = by_type(real_groups(model))
    got = by_type(apply_alignment_rule(real_groups(model), standalone_spec()))
    for t in ref:
        for k in ("lr", "weight_decay", "eps"):
            assert got[t][k] == pytest.approx(ref[t][k]), (t, k)
    assert standalone_spec().unembed_init_multiplier(512) == 1.0


def test_standalone_full_alignment_is_completep_at_every_width():
    for width in (256, 1024):
        model = tiny_model(width)
        ref = by_type(real_groups(model))
        spec = standalone_spec(a=1.0, omega=1.0)
        got = by_type(apply_alignment_rule(real_groups(model), spec))
        for t in ref:
            for k in ("lr", "weight_decay", "eps"):
                assert got[t][k] == pytest.approx(ref[t][k]), (width, t, k)
        assert spec.unembed_init_multiplier(width) == 1.0


@pytest.mark.parametrize("width", [256, 1024])
def test_standalone_exponents(width):
    """lr0 * m^-a for hidden matrices; unembedding lr0 * m^-a after absorbing the 1/m logit multiplier."""
    m, a = width / 512, 0.75
    base = by_type(real_groups(tiny_model(512)))          # CompleteP at the base width = the rule at the base width
    got = by_type(apply_alignment_rule(real_groups(tiny_model(width)), standalone_spec(a)))
    for t in ("q", "k", "v", "gate", "up", "down"):
        assert got[t]["lr"] == pytest.approx(base[t]["lr"] * m ** -a), t
        assert got[t]["weight_decay"] == pytest.approx(base[t]["weight_decay"] * m ** a), t
    # o_proj: fan-in 32 x 64 at every width -> no width factor at all
    assert got["o"]["lr"] == pytest.approx(base["o"]["lr"])
    assert got["o"]["weight_decay"] == pytest.approx(base["o"]["weight_decay"])
    # unembedding: stored-weight lr m^(1 - a); effective (multiplier-free) lr = stored lr / m = lr0 * m^-a
    assert got["unembed"]["lr"] == pytest.approx(LR * m ** (1 - a))
    assert got["unembed"]["lr"] / m == pytest.approx(LR * m ** -a)
    # embedding and gains: no width factor
    for t in ("embed", "block_rmsnorm", "final_rmsnorm"):
        assert got[t]["lr"] == pytest.approx(base[t]["lr"]), t


@pytest.mark.parametrize("width", [256, 1024])
def test_standalone_keeps_decay_rate_per_step(width):
    """lr * wd of every group equals CompleteP's (which is width-independent)."""
    model = tiny_model(width)
    ref = {g["group_name"]: g["lr"] * g["weight_decay"] for g in real_groups(model)}
    got = {g["group_name"]: g["lr"] * g["weight_decay"]
           for g in apply_alignment_rule(real_groups(model), standalone_spec())}
    assert got == pytest.approx(ref)
    assert sum(v > 0 for v in got.values()) > 0


@pytest.mark.parametrize("width", [256, 1024])
def test_standalone_eps_follows_the_backpropagated_scale(width):
    m = width / 512
    model = tiny_model(width)
    ref = by_type(real_groups(model))
    got = by_type(apply_alignment_rule(real_groups(model), standalone_spec()))
    for t in ref:
        factor = 1.0 if t == "unembed" else m ** 0.5
        assert got[t]["eps"] == pytest.approx(ref[t]["eps"] * factor), t


def test_logits_at_init_are_width_independent_only_under_the_standalone_rule():
    """omega_output = 1/2: logit rms at initialisation is the same at every width; CompleteP's shrinks like m^-1/2."""
    def logit_rms(width, spec):
        model = tiny_model(width, vocab=4096, seed=1)
        if spec is not None:
            init_unembedding(model, spec)
        h = torch.randn(64, width)                      # unit-rms features, as after the final RMSNorm
        with torch.no_grad():
            return float(model.lm_head(h).pow(2).mean().sqrt())

    spec = standalone_spec()
    cp = [logit_rms(w, None) for w in (256, 1024)]
    al = [logit_rms(w, spec) for w in (256, 1024)]
    assert cp[1] / cp[0] == pytest.approx(0.5, rel=0.05)          # (1024 / 256)^-1/2
    assert al[1] / al[0] == pytest.approx(1.0, rel=0.05)
    assert al[0] == pytest.approx(logit_rms(512, None), rel=0.05)  # and equal to CompleteP's at the base width


def test_init_shares_the_random_draw_with_completep():
    a, b = tiny_model(1024, seed=3), tiny_model(1024, seed=3)
    f = init_unembedding(b, standalone_spec())
    assert f == pytest.approx(2 ** 0.5)
    assert torch.allclose(b.lm_head.weight, a.lm_head.weight * f)
    for (n1, p1), (_, p2) in zip(a.named_parameters(), b.named_parameters()):
        if not n1.startswith("lm_head"):
            assert torch.equal(p1, p2), n1


def test_spec_must_match_the_models_base():
    old_chain = AlignmentSpec.constant("s", 0.75, BASE_CFG, standalone=True)   # MLP 8192 at every width
    with pytest.raises(ValueError, match="base configuration"):
        old_chain.check_model_config(tiny_model(1024).config)
    standalone_spec().check_model_config(tiny_model(1024).config)
    AlignmentSpec.constant("s", 0.75, BASE_CFG).check_model_config(tiny_model(1024).config)   # legacy: not checked


def test_marked_checkpoint_needs_a_spec(tmp_path):
    cfg = SimpleNamespace(**MLP4_BASE, base_hidden_size=512, base_intermediate_size=2048)
    assert resolve_spec(None, cfg) is None                         # unmarked + no spec = CompleteP
    path = tmp_path / "s.json"
    standalone_spec().save(path)
    spec = resolve_spec(str(path), cfg)
    assert spec.standalone
    mark_config(cfg, spec)
    with pytest.raises(ValueError, match="standalone alignment parametrization"):
        resolve_spec(None, cfg)
    assert resolve_spec("completep", cfg) is None                  # explicit opt-out
    assert resolve_spec(str(path), cfg).name == "s"


def test_standalone_rejects_explicit_multipliers():
    with pytest.raises(ValueError, match="standalone"):
        AlignmentSpec(name="x", base_fan_in=base_fan_in_from_config(MLP4_BASE), standalone=True,
                      lr_multipliers={"q": 2.0}, target_hidden_size=1024)


def test_shipped_standalone_spec():
    spec = AlignmentSpec.load(Path(__file__).resolve().parents[2] / "scripts/config/practical"
                              / "align_mid_standalone_w512base_mlp4.json")
    assert spec.standalone and spec.omega_output == 0.5 and spec.base_steps is None
    assert all(spec.exponent(t) == 0.75 for t in ("q", "k", "v", "gate", "up", "down", "unembed"))
    spec.check_model_config(tiny_model(256).config)
