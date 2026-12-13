"""Semantics-preserving WorldStereo sparse-spatial transformer optimizations."""

from __future__ import annotations

import functools
import types
from typing import Any

import torch
import torch.nn.functional as functional


SUPPORTED_SSM_OPTIMIZATIONS = frozenset({"none", "elementwise"})


@torch.compile(fullgraph=True, dynamic=True)
def _compiled_norm_modulate(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse FP32 LayerNorm with Wan's scale-and-shift modulation."""

    normalized = functional.layer_norm(
        hidden_states.float(),
        (hidden_states.shape[-1],),
        weight=None,
        bias=None,
        eps=eps,
    )
    return (normalized * (1 + scale) + shift).type_as(hidden_states)


@torch.compile(fullgraph=True, dynamic=True)
def _compiled_rms_norm_rotary(
    projected: torch.Tensor,
    weight: torch.Tensor,
    frequencies_cos: torch.Tensor,
    frequencies_sin: torch.Tensor,
    eps: float,
    heads: int,
) -> torch.Tensor:
    """Fuse Q/K RMSNorm, head reshaping, and rotary embedding."""

    normalized = functional.rms_norm(
        projected,
        (projected.shape[-1],),
        weight=weight,
        eps=eps,
    ).unflatten(2, (heads, -1))
    first, second = normalized.unflatten(-1, (-1, 2)).unbind(-1)
    cosine = frequencies_cos[..., 0::2]
    sine = frequencies_sin[..., 1::2]
    return (
        torch.stack(
            (
                first * cosine - second * sine,
                first * sine + second * cosine,
            ),
            dim=-1,
        )
        .flatten(-2)
        .type_as(projected)
    )


@torch.compile(fullgraph=True, dynamic=True)
def _compiled_gated_residual(
    hidden_states: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fuse Wan's FP32 gated residual update and dtype restoration."""

    return (hidden_states.float() + update.float() * gate).type_as(hidden_states)


@torch.compile(fullgraph=True, dynamic=True)
def _compiled_add(
    hidden_states: torch.Tensor,
    update: torch.Tensor,
) -> torch.Tensor:
    """Compile the cross-attention residual addition as one local operation."""

    return hidden_states + update


class _ElementwiseCombinedStreamProcessor:
    """Project reference and generated streams together before FA3 attention."""

    def __init__(self, fallback: Any, attention_module: Any) -> None:
        self.sp_size = int(fallback.sp_size)
        self._fallback = fallback
        self._attention_module = attention_module

    def __call__(
        self,
        attention: Any,
        hidden_states: torch.Tensor,
        ref_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        rotary_emb_ref: tuple[torch.Tensor, torch.Tensor] | None = None,
        f: int | None = None,
        h: int | None = None,
        w: int | None = None,
        ref_index: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the accepted fused path only for the worker's single-GPU mode."""

        if self.sp_size != 1:
            return self._fallback(
                attention,
                hidden_states,
                ref_states,
                encoder_hidden_states,
                attention_mask,
                rotary_emb,
                rotary_emb_ref,
                f,
                h,
                w,
                ref_index,
                **kwargs,
            )
        if ref_states is None:
            raise ValueError("WorldStereo sparse-spatial attention requires ref_states")
        if (rotary_emb is None) != (rotary_emb_ref is None):
            raise ValueError("hidden and reference rotary embeddings must be paired")

        ref_length = int(ref_states.shape[1])
        combined_states = torch.cat((ref_states, hidden_states), dim=1)
        query = attention.to_q(combined_states)
        key = attention.to_k(combined_states)
        value = attention.to_v(combined_states).unflatten(
            2,
            (attention.heads, -1),
        )

        if rotary_emb is not None and rotary_emb_ref is not None:
            combined_cosine = torch.cat((rotary_emb_ref[0], rotary_emb[0]), dim=1)
            combined_sine = torch.cat((rotary_emb_ref[1], rotary_emb[1]), dim=1)
            query = _compiled_rms_norm_rotary(
                query,
                attention.norm_q.weight,
                combined_cosine,
                combined_sine,
                float(attention.norm_q.eps),
                int(attention.heads),
            )
            key = _compiled_rms_norm_rotary(
                key,
                attention.norm_k.weight,
                combined_cosine,
                combined_sine,
                float(attention.norm_k.eps),
                int(attention.heads),
            )
        else:
            query = attention.norm_q(query).unflatten(2, (attention.heads, -1))
            key = attention.norm_k(key).unflatten(2, (attention.heads, -1))

        head_dim = int(query.shape[-1])
        if self._attention_module.FLASH_ATTN_AVAILABLE:
            combined_output = self._attention_module.flash_attn_func(
                query,
                key,
                value,
                softmax_scale=head_dim**-0.5,
                causal=False,
            )
        else:
            combined_output = functional.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            ).transpose(1, 2)

        combined_output = combined_output.flatten(2, 3).type_as(query)
        combined_output = attention.to_out[0](combined_output)
        combined_output = attention.to_out[1](combined_output)
        ref_output = combined_output[:, :ref_length]
        hidden_output = combined_output[:, ref_length:]
        return hidden_output, ref_output


def _install_elementwise_block(block: Any) -> None:
    """Replace one Wan sparse-spatial block with the accepted fused forward."""

    original_forward = block.forward

    @functools.wraps(original_forward)
    def elementwise_forward(
        owner: Any,
        hidden_states: torch.Tensor,
        ref_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        rotary_emb_ref: tuple[torch.Tensor, torch.Tensor],
        f: int | None = None,
        h: int | None = None,
        w: int | None = None,
        ref_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the fused inference path while retaining uncommon-format fallback."""

        if temb.ndim == 4:
            return original_forward(
                hidden_states,
                ref_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
                rotary_emb_ref,
                f,
                h,
                w,
                ref_index,
            )

        (
            shift_msa,
            scale_msa,
            gate_msa,
            cross_shift_msa,
            cross_scale_msa,
            cross_gate_msa,
        ) = (owner.scale_shift_table + temb.float()).chunk(6, dim=1)

        norm_hidden = _compiled_norm_modulate(
            hidden_states,
            scale_msa,
            shift_msa,
            float(owner.norm1.eps),
        )
        norm_ref = _compiled_norm_modulate(
            ref_states,
            scale_msa,
            shift_msa,
            float(owner.norm1.eps),
        )
        attention_output, ref_attention_output = owner.attn1(
            norm_hidden,
            norm_ref,
            encoder_hidden_states,
            None,
            rotary_emb,
            rotary_emb_ref,
            f,
            h,
            w,
            ref_index,
        )
        hidden_states = _compiled_gated_residual(
            hidden_states,
            attention_output,
            gate_msa,
        )
        ref_states = _compiled_gated_residual(
            ref_states,
            ref_attention_output,
            gate_msa,
        )

        norm_hidden = owner.norm2(hidden_states.float()).type_as(hidden_states)
        attention_output = owner.attn2(
            norm_hidden,
            encoder_hidden_states,
            None,
            None,
        )
        hidden_states = _compiled_add(hidden_states, attention_output)

        ref_length = int(ref_states.shape[1])
        combined_states = torch.cat((ref_states, hidden_states), dim=1)
        combined_norm = _compiled_norm_modulate(
            combined_states,
            cross_scale_msa,
            cross_shift_msa,
            float(owner.norm3.eps),
        )
        feed_forward_output = owner.ffn(combined_norm)
        combined_states = _compiled_gated_residual(
            combined_states,
            feed_forward_output,
            cross_gate_msa,
        )
        ref_states = combined_states[:, :ref_length]
        hidden_states = combined_states[:, ref_length:]
        return hidden_states, ref_states

    block.forward = types.MethodType(elementwise_forward, block)


def install_worldstereo_ssm_optimization(worldstereo: Any, mode: str) -> int:
    """Install the selected single-GPU optimization on a loaded WorldStereo model."""

    normalized = mode.strip().lower()
    if normalized not in SUPPORTED_SSM_OPTIMIZATIONS:
        raise ValueError(
            f"unsupported WorldStereo SSM optimization {mode!r}; "
            f"expected one of {sorted(SUPPORTED_SSM_OPTIMIZATIONS)}"
        )
    if normalized == "none":
        return 0

    from models import attention as attention_module  # noqa: PLC0415

    patched = 0
    for block in worldstereo.pipeline.transformer.blocks:
        block.attn1.set_processor(
            _ElementwiseCombinedStreamProcessor(
                block.attn1.processor,
                attention_module,
            )
        )
        _install_elementwise_block(block)
        patched += 1
    return patched
