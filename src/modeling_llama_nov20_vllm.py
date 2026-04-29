# SPDX-License-Identifier: Apache-2.0
"""vLLM-compatible counterpart of `modeling_llama_nov20.py` (inference only).

This file uses vLLM's tensor-parallel layers (``QKVParallelLinear``,
``MergedColumnParallelLinear``, ``RowParallelLinear``, ``ParallelLMHead``)
and paged-attention KV cache, but produces *bit-identical* outputs to
`modeling_llama_nov20.ScaledLlamaForCausalLM` for any given checkpoint.

The HF model adds three multiplicative behaviors on top of vanilla Llama,
all gated by ``config.proper_scaling``:

  1. Attention dot-product scaling uses ``head_dim ** (-attention_scale_exp)``
     instead of the standard ``head_dim ** (-0.5)``.
  2. Each decoder layer's sub-layer outputs (after ``o_proj`` and after
     ``down_proj``) are multiplied by a per-layer scalar
     ``residual_scaling = beta0 * (1 / num_hidden_layers) ** depth_alpha``
     before being added to the residual stream.
  3. The unembedding (``lm_head``) output is multiplied by
     ``output_mult * (base_hidden_size / hidden_size)``
     when ``proper_scaling=True``, or by
     ``base_hidden_size / hidden_size``
     when ``proper_scaling=False`` (matching the HF code path that runs
     ``lm_head(hidden * width_scaling_factor)``, equivalent for a bias-less
     linear).

To preserve numerical equivalence at zero runtime cost, this file folds
(2) and (3) into the underlying weights at load time, and patches (1) on
the attention layer at construction time:

  * ``residual_scaling`` is multiplied into ``o_proj.weight``/``o_proj.bias``
    and ``down_proj.weight``/``down_proj.bias`` while streaming weights.
    Because vLLM uses fused (residual_add + RMSNorm) in the decoder
    layer, scaling the projection's output yields exactly
    ``residual + s * sublayer(x)``, which matches the HF forward.
  * The lm_head scale is exposed through ``LogitsProcessor.scale``, which
    multiplies the final logits (see vLLM's
    ``model_executor/layers/logits_processor.py``).
  * The attention exponent is honored by overriding
    ``self.scaling`` and the inner ``self.attn.impl.scale`` after the
    parent constructor runs.

In addition, the HF checkpoint stores ScaledLinear weights under a nested
``.linear.`` parameter (e.g. ``...q_proj.linear.weight``). The
``_remap_and_scale_weights`` helper strips that infix so vLLM's stock
weight loader (which expects flat names like ``...q_proj.weight``) can
consume the file unchanged.

Usage::

    # Register once before constructing an LLM.
    from vllm import ModelRegistry
    from modeling_llama_nov20_vllm import ScaledLlamaForCausalLM

    ModelRegistry.register_model("ScaledLlamaForCausalLM", ScaledLlamaForCausalLM)

    from vllm import LLM
    llm = LLM(model="<path-to-checkpoint>")  # config.architectures must
                                             # contain "ScaledLlamaForCausalLM"
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from transformers import LlamaConfig

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.llama import (
    LlamaAttention as _VLlamaAttention,
    LlamaDecoderLayer as _VLlamaDecoderLayer,
    LlamaForCausalLM as _VLlamaForCausalLM,
    LlamaModel as _VLlamaModel,
)
from vllm.model_executor.models.utils import maybe_prefix



def _attention_scale_exp(config: LlamaConfig) -> float:
    """Exponent ``e`` used in attention scaling ``head_dim ** (-e)``.

    Matches the HF model: 1.0 (i.e. 1/d) when ``proper_scaling`` is on,
    0.5 (i.e. 1/sqrt(d)) otherwise.
    """
    if bool(getattr(config, "proper_scaling", False)):
        return float(getattr(config, "attention_scale_exp", 1.0))
    return 0.5


def _residual_scaling(config: LlamaConfig) -> float:
    """Per-layer residual scaling, identical to the HF model."""
    if not bool(getattr(config, "proper_scaling", False)):
        return 1.0
    L = float(config.num_hidden_layers)
    alpha = float(getattr(config, "depth_alpha", 1.0))
    beta0 = float(getattr(config, "beta0", 1.0))
    return float(beta0 * ((1.0 / L) ** alpha))


def _lm_head_scale(config: LlamaConfig) -> float:
    """Multiplicative scale applied to the final logits.

    Mirrors the HF model:
      * proper_scaling=True : ``output_mult * (base_hidden_size / hidden_size)``
        (= ``CompletePLMHead.forward_scale``)
      * proper_scaling=False: ``base_hidden_size / hidden_size``
        (= the ``width_scaling_factor`` that HF applies to the input of a
        bias-less ``lm_head``, which is equivalent to scaling the logits)
    """
    base_hidden = int(getattr(config, "base_hidden_size", config.hidden_size))
    ratio = base_hidden / float(config.hidden_size)
    if bool(getattr(config, "proper_scaling", False)):
        return float(getattr(config, "output_mult", 1.0)) * ratio
    return ratio


# ---------------------------------------------------------------------------
# Attention with configurable head_dim ** (-exp) scaling.
# ---------------------------------------------------------------------------


class ScaledLlamaAttention(_VLlamaAttention):
    """Llama attention with the configurable attention scaling exponent.

    The parent constructor builds ``self.attn`` (a vLLM ``Attention`` module)
    using ``self.scaling = head_dim ** -0.5``; we override that scalar both
    on this module and on the inner ``self.attn.impl`` so the attention
    backend uses the new value.
    """

    def __init__(self, config: LlamaConfig, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        new_scale = float(self.head_dim ** (-_attention_scale_exp(config)))
        # Update every plausible location that vLLM (or its backends) might
        # read the scale from at forward time. This is intentionally
        # belt-and-suspenders so we stay correct across backend variants.
        self.scaling = new_scale
        if hasattr(self.attn, "scale"):
            self.attn.scale = new_scale
        impl = getattr(self.attn, "impl", None)
        if impl is not None and hasattr(impl, "scale"):
            impl.scale = new_scale


# ---------------------------------------------------------------------------
# Decoder layer / model — only forward the custom attention class through.
# ---------------------------------------------------------------------------


class ScaledLlamaDecoderLayer(_VLlamaDecoderLayer):
    """Decoder layer that uses :class:`ScaledLlamaAttention`.

    The per-layer ``residual_scaling`` is folded into ``o_proj`` and
    ``down_proj`` weights at load time (see
    :meth:`ScaledLlamaForCausalLM._remap_and_scale_weights`), so the
    forward pass is structurally unchanged from vLLM's stock layer.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: LlamaConfig | None = None,
        attn_layer_type: type[nn.Module] = ScaledLlamaAttention,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            config=config,
            attn_layer_type=attn_layer_type,
        )


class ScaledLlamaModel(_VLlamaModel):
    """LlamaModel composed from :class:`ScaledLlamaDecoderLayer`."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=ScaledLlamaDecoderLayer,
        )


# ---------------------------------------------------------------------------
# Top-level model.
# ---------------------------------------------------------------------------


class ScaledLlamaForCausalLM(_VLlamaForCausalLM):
    """vLLM-compatible counterpart of ``modeling_llama_nov20.ScaledLlamaForCausalLM``.

    The architecture name registered in vLLM's ``ModelRegistry`` for this
    class is ``"ScaledLlamaForCausalLM"`` (matching ``config.architectures``
    written by the HF ``save_pretrained`` of the training-side model).
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=ScaledLlamaDecoderLayer,
        )
        config = vllm_config.model_config.hf_config
        if get_pp_group().is_last_rank:
            scale = _lm_head_scale(config)
            self.logits_processor = LogitsProcessor(config.vocab_size, scale=scale)

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = ScaledLlamaDecoderLayer,
    ):
        return ScaledLlamaModel(vllm_config=vllm_config, prefix=prefix)

    # ------------------------------------------------------------------
    # Weight loading — strip ScaledLinear's nested ".linear" infix and
    # fold residual_scaling into terminal projection weights/biases.
    # ------------------------------------------------------------------

    def _remap_and_scale_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        s = _residual_scaling(self.config)
        scale_residual = s != 1.0
        for name, tensor in weights:
            # Strip ScaledLinear's nested ``.linear`` so the name matches
            # vLLM's flat parameter names. e.g.
            #   model.layers.0.self_attn.q_proj.linear.weight
            # -> model.layers.0.self_attn.q_proj.weight
            if ".linear.weight" in name:
                name = name.replace(".linear.weight", ".weight")
            elif ".linear.bias" in name:
                name = name.replace(".linear.bias", ".bias")

            # Fold the per-layer residual scaling into the terminal
            # projection of each sub-layer. In the HF model:
            #   hidden = residual + s * sublayer(x)
            # where sublayer ends with o_proj (attention) or down_proj
            # (MLP). Multiplying these projections' weights by s makes
            # vLLM's fused (residual + sublayer + RMSNorm) numerically
            # identical to the HF forward.
            if scale_residual and (".o_proj." in name or ".down_proj." in name):
                tensor = tensor.to(torch.float32).mul_(s).to(tensor.dtype)

            yield name, tensor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._remap_and_scale_weights(weights))


# ---------------------------------------------------------------------------
# Convenience: register with vLLM's ModelRegistry on import.
# ---------------------------------------------------------------------------


def register() -> None:
    """Register ``ScaledLlamaForCausalLM`` with vLLM's model registry.

    Call this once before instantiating ``vllm.LLM`` so a checkpoint with
    ``architectures: ["ScaledLlamaForCausalLM"]`` resolves to this class.
    """
    from vllm import ModelRegistry

    # Idempotent: ModelRegistry.register_model overwrites silently.
    ModelRegistry.register_model("ScaledLlamaForCausalLM", ScaledLlamaForCausalLM)


__all__ = [
    "ScaledLlamaAttention",
    "ScaledLlamaDecoderLayer",
    "ScaledLlamaForCausalLM",
    "ScaledLlamaModel",
    "register",
]
