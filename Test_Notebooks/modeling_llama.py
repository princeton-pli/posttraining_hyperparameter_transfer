# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Callable
from typing import Optional

import torch
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub, use_kernel_func_from_hub, use_kernelized_func
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.models.llama.configuration_llama import LlamaConfig

# try:
#     from transformers.utils.generic import merge_with_config_defaults
# except ImportError:
#     def merge_with_config_defaults(func):
#         @wraps(func)
#         def wrapper(self, *args, **kwargs):
#             if kwargs.get("use_cache") is None and hasattr(self, "config"):
#                 use_cache = getattr(self.config, "use_cache", None)
#                 if getattr(self, "gradient_checkpointing", False) and self.training and use_cache:
#                     use_cache = False
#                 kwargs["use_cache"] = use_cache
#             return func(self, *args, **kwargs)
#         return wrapper


logger = logging.get_logger(__name__)


class ScaledLinear(nn.Module):
    def __init__(
        self,
        fan_in: int,
        fan_out: int,
        bias: bool,
        config,
        base_fan_in: int | None = None,
        forward_scale: float | None = None,
        init_std: float | None = None,
        role: str = "hidden_matrix",
    ):
        super().__init__()
        self.fan_in = int(fan_in)
        self.fan_out = int(fan_out)
        self.base_fan_in = int(base_fan_in if base_fan_in is not None else fan_in)
        self.forward_scale = float(forward_scale if forward_scale is not None else fan_in**-0.5)
        self.init_std = float(init_std if init_std is not None else getattr(config, "raw_init_std", 1.0))
        self.role = role
        self.linear = nn.Linear(fan_in, fan_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(fan_out)) if bias else None

    def forward(self, x):
        y = self.forward_scale * self.linear(x)
        if self.bias is not None:
            y = y + self.bias
        return y


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: LlamaConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
            device (`torch.device`):
                The device to use for initialization of the inverse frequencies.
            seq_len (`int`, *optional*):
                The current sequence length. Unused for this type of RoPE.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        d = config.hidden_size
        d_ff = config.intermediate_size
        base_d = getattr(config, "base_hidden_size", d)
        base_d_ff = getattr(config, "base_intermediate_size", d_ff)
        self.gate_proj = ScaledLinear(
            d,
            d_ff,
            bias=config.mlp_bias,
            config=config,
            base_fan_in=base_d,
            forward_scale=d**-0.5,
            init_std=1.0,
            role="hidden_matrix",
        )
        self.up_proj = ScaledLinear(
            d,
            d_ff,
            bias=config.mlp_bias,
            config=config,
            base_fan_in=base_d,
            forward_scale=d**-0.5,
            init_std=1.0,
            role="hidden_matrix",
        )
        self.down_proj = ScaledLinear(
            d_ff,
            d,
            bias=config.mlp_bias,
            config=config,
            base_fan_in=base_d_ff,
            forward_scale=d_ff**-0.5,
            init_std=1.0,
            role="hidden_matrix",
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


@use_kernelized_func(apply_rotary_pos_emb)
class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_scale_exp = getattr(config, "attention_scale_exp", 0.5)
        self.scaling = self.head_dim ** (-self.attention_scale_exp)
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        d = config.hidden_size
        qkv_forward_scale = d**-0.5
        qkv_base_fan_in = getattr(config, "base_hidden_size", d)
        self.q_proj = ScaledLinear(
            d,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            base_fan_in=qkv_base_fan_in,
            forward_scale=qkv_forward_scale,
            init_std=1.0,
            role="hidden_matrix",
        )
        self.k_proj = ScaledLinear(
            d,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            base_fan_in=qkv_base_fan_in,
            forward_scale=qkv_forward_scale,
            init_std=1.0,
            role="hidden_matrix",
        )
        self.v_proj = ScaledLinear(
            d,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            base_fan_in=qkv_base_fan_in,
            forward_scale=qkv_forward_scale,
            init_std=1.0,
            role="hidden_matrix",
        )
        o_fan_in = config.num_attention_heads * self.head_dim
        o_base_fan_in = getattr(config, "base_hidden_size", d)
        self.o_proj = ScaledLinear(
            o_fan_in,
            d,
            bias=config.attention_bias,
            config=config,
            base_fan_in=o_base_fan_in,
            forward_scale=o_fan_in**-0.5,
            init_std=1.0,
            role="hidden_matrix",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class LlamaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        base_L = getattr(config, "base_num_hidden_layers", config.num_hidden_layers)
        alpha_L = getattr(config, "depth_alpha", 1.0)
        beta0 = getattr(config, "beta0", 1.0)
        self.residual_scaling = float(beta0 * (base_L / config.num_hidden_layers) ** alpha_L)

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + self.residual_scaling * hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.residual_scaling * hidden_states
        return hidden_states


@auto_docstring
class LlamaPreTrainedModel(PreTrainedModel):
    config: LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaDecoderLayer,
        "attentions": LlamaAttention,
    }

    def _init_weights(self, module):
        if isinstance(module, ScaledLinear):
            module.linear.weight.data.normal_(mean=0.0, std=float(module.init_std))
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, LlamaRMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, nn.Linear):
            raw_init_std = float(getattr(self.config, "raw_init_std", 1.0))
            module.weight.data.normal_(mean=0.0, std=raw_init_std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            embed_init_std = float(getattr(self.config, "embedding_init_std", 1.0))
            module.weight.data.normal_(mean=0.0, std=embed_init_std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def test_init_weights(self, module):
        return self._init_weights(module)


@auto_docstring
class LlamaModel(LlamaPreTrainedModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = set()
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        config.tie_word_embeddings = False
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        d = config.hidden_size
        base_d = getattr(config, "base_hidden_size", d)
        self.lm_head = ScaledLinear(
            d,
            config.vocab_size,
            bias=False,
            config=config,
            base_fan_in=base_d,
            forward_scale=base_d / d,
            init_std=1.0,
            role="readout_matrix",
        )
        self.config = config
        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaPreTrainedModel): ...


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaPreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


class LlamaForTokenClassification(GenericForTokenClassification, LlamaPreTrainedModel): ...


def build_bordelon_adamw_param_groups(
    model,
    lr_base: float,
    weight_decay_base: float,
    readout_weight_decay: float | None = None,
):
    """
    Return AdamW parameter groups for raw N(0,1) stored weights with explicit forward scales.

    Hidden matrices use 1/sqrt(fan_in) forward prefactors and therefore get
    lr ~ fan_in^{-1/2}, wd ~ fan_in^{1/2} relative to the base model.

    The LM head uses direct µP readout logits = (base_d / d) U h, so it gets
    base LR and base readout weight decay, not the hidden-matrix LR/WD rule.
    """
    cfg = model.config
    L = float(cfg.num_hidden_layers)
    base_L = float(getattr(cfg, "base_num_hidden_layers", cfg.num_hidden_layers))
    alpha_L = float(getattr(cfg, "depth_alpha", 1.0))
    depth_lr_mult = (L / base_L) ** (alpha_L - 1.0)

    if readout_weight_decay is None:
        readout_weight_decay = weight_decay_base

    groups = []
    seen = set()

    def add_param(param, *, lr, weight_decay, group_name):
        if param is None or not param.requires_grad:
            return
        pid = id(param)
        if pid in seen:
            return
        seen.add(pid)
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "group_name": group_name,
            }
        )

    for module_name, module in model.named_modules():
        if isinstance(module, ScaledLinear):
            role = getattr(module, "role", "hidden_matrix")

            if role == "readout_matrix" or module_name.endswith("lm_head"):
                add_param(
                    module.linear.weight,
                    lr=lr_base,
                    weight_decay=readout_weight_decay,
                    group_name=f"readout_matrix.weight:{module_name}",
                )
                add_param(
                    module.bias,
                    lr=lr_base,
                    weight_decay=0.0,
                    group_name=f"readout_matrix.bias:{module_name}",
                )
                continue

            width_mult = float(module.fan_in) / float(module.base_fan_in)
            matrix_lr = lr_base * (width_mult**-0.5) * depth_lr_mult
            matrix_wd = weight_decay_base * (width_mult**0.5)

            add_param(
                module.linear.weight,
                lr=matrix_lr,
                weight_decay=matrix_wd,
                group_name=f"{role}.weight:{module_name}",
            )
            add_param(
                module.bias,
                lr=lr_base * depth_lr_mult,
                weight_decay=0.0,
                group_name=f"{role}.bias:{module_name}",
            )

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue

        is_block_norm = ".layers." in name and name.endswith("layernorm.weight")
        is_final_norm = name.endswith("model.norm.weight") or name == "model.norm.weight"
        is_embedding = name.endswith("embed_tokens.weight") or "embed_tokens.weight" in name
        is_bias = name.endswith(".bias")
        is_vector = param.ndim <= 1

        if is_block_norm:
            add_param(
                param,
                lr=lr_base * depth_lr_mult,
                weight_decay=0.0,
                group_name=f"block_rmsnorm:{name}",
            )
        elif is_final_norm:
            add_param(
                param,
                lr=lr_base,
                weight_decay=0.0,
                group_name=f"final_rmsnorm:{name}",
            )
        elif is_embedding:
            add_param(
                param,
                lr=lr_base,
                weight_decay=0.0,
                group_name=f"embedding:{name}",
            )
        elif is_bias or is_vector:
            add_param(
                param,
                lr=lr_base * depth_lr_mult,
                weight_decay=0.0,
                group_name=f"bias_or_vector:{name}",
            )
        else:
            d = float(getattr(cfg, "hidden_size"))
            base_d = float(getattr(cfg, "base_hidden_size", cfg.hidden_size))
            width_mult = d / base_d
            add_param(
                param,
                lr=lr_base * (width_mult**-0.5) * depth_lr_mult,
                weight_decay=weight_decay_base * (width_mult**0.5),
                group_name=f"fallback_matrix:{name}",
            )

    return groups


def make_bordelon_adamw_optimizer(
    model,
    lr_base: float,
    weight_decay_base: float,
    readout_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
):
    return torch.optim.AdamW(
        build_bordelon_adamw_param_groups(
            model,
            lr_base=lr_base,
            weight_decay_base=weight_decay_base,
            readout_weight_decay=readout_weight_decay,
        ),
        lr=lr_base,
        betas=betas,
        eps=eps,
    )


__all__ = [
    "build_bordelon_adamw_param_groups",
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaPreTrainedModel",
    "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering",
    "LlamaForTokenClassification",
    "make_bordelon_adamw_optimizer",
]
