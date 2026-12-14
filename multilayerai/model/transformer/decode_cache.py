from typing import TYPE_CHECKING, Iterator, Optional

import torch
from torch import Tensor, nn

from multilayerai.activation import ACTIVATIONS_BY_NAME
from multilayerai.configuration.transformer_architecture import validate_kv_cache
from multilayerai.model.layers.fan import AttentionFourierFeatures
from multilayerai.model.layers.layer_norm import LayerNorm
from multilayerai.model.layers.layer_token_embedding import LayerTokenEmbedding
from multilayerai.model.layers.linear import Linear
from multilayerai.model.layers.mha import MultiheadAttention
from multilayerai.model.layers.positional_encoding import (
    LearnedAbsolutePositionalEncoding,
    SinusoidalPositionalEncoding,
    add_absolute_positions,
)
from multilayerai.model.layers.rotary_position_embedding import (
    apply_rotary_position_embedding,
    rotary_position_factors,
)
from multilayerai.model.transformer.blocks.attention import (
    CausalSelfAttention,
    CrossAttention,
    GlobalSelfAttention,
)
from multilayerai.model.transformer.blocks.decoder import DecoderBlock
from multilayerai.model.transformer.blocks.encoder import EncoderBlock
from multilayerai.model.transformer.blocks.feed_forward import FeedForward, SwiGLU

if TYPE_CHECKING:
    from multilayerai.model.transformer.transformer_inverse_designer import (
        TransformerInverseDesigner,
    )


_ORIGINAL_LAYER_ROLES = LayerTokenEmbedding.layer_roles
_POSITIONAL_ENCODERS = {
    "rope": nn.Identity,
    "sinusoidal": SinusoidalPositionalEncoding,
    "learned_absolute": LearnedAbsolutePositionalEncoding,
}

# Incremental evaluation bypasses or changes the inputs to these forward methods.
_ORIGINAL_FORWARD = {
    layer: layer.forward
    for layer in (
        *_POSITIONAL_ENCODERS.values(),
        *ACTIVATIONS_BY_NAME.values(),
        nn.ModuleList,
        nn.Embedding,
        LayerNorm,
        Linear,
        AttentionFourierFeatures,
        EncoderBlock,
        GlobalSelfAttention,
        SwiGLU,
        LayerTokenEmbedding,
        FeedForward,
        nn.Sequential,
        DecoderBlock,
        CausalSelfAttention,
        CrossAttention,
        MultiheadAttention,
    )
}


def _has_original_forward(layer: nn.Module) -> bool:
    forward = _ORIGINAL_FORWARD.get(type(layer))
    return forward is not None and layer.forward == forward.__get__(layer)


def _supports_cached_block(block: DecoderBlock) -> bool:
    if type(block) is not DecoderBlock:
        return False
    causal = block._causal_self_attention
    cross = block._cross_attention
    # The two attentions share a table of rotary factors.
    return (
        type(causal) is CausalSelfAttention
        and type(cross) is CrossAttention
        and type(causal.mha) is MultiheadAttention
        and type(cross.mha) is MultiheadAttention
        and causal.mha.use_rotary_embeddings == cross.mha.use_rotary_embeddings
        and causal.mha.head_dim == cross.mha.head_dim
    )


def requires_full_prefix_forward(model: "TransformerInverseDesigner") -> bool:
    # Hooks and attention interventions may change the prefix between steps.
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
    ):
        return True
    if type(model.layer_embedding) is not LayerTokenEmbedding:
        return True
    if model.layer_embedding.layer_roles != _ORIGINAL_LAYER_ROLES.__get__(
        model.layer_embedding
    ):
        return True
    if (
        type(model.positional_encoder)
        is not _POSITIONAL_ENCODERS[model.position_embedding_type]
    ):
        return True
    if not all(_supports_cached_block(block) for block in model.decoder_blocks):
        return True
    for name, module in model.named_modules(remove_duplicate=False):
        # A nested positional table would restart at index zero on every token.
        if isinstance(
            module, (LearnedAbsolutePositionalEncoding, SinusoidalPositionalEncoding)
        ) and name not in ("positional_encoder", "rta_positional_encoder"):
            return True
        if module is not model and not _has_original_forward(module):
            return True
        if module._forward_hooks or module._forward_pre_hooks:
            return True
        if isinstance(module, MultiheadAttention) and (
            module.capture_head_tensors
            or module.capture_attention_pattern
            or module.attention_pattern_override is not None
            or module.value_override is not None
            or module.head_out_override is not None
            or module.head_out_patch_spec is not None
        ):
            return True
    return False


class DecoderBlockState:
    def __init__(self, block: DecoderBlock, context: Tensor, max_steps: int) -> None:
        self.block = block
        self.max_steps = max_steps
        cross = block._cross_attention
        inputs = cross.features(context)
        attention = cross.mha
        keys = attention._project(inputs, attention.W_K, attention.b_K)
        self.factors = (
            rotary_position_factors(keys, max(keys.size(1), max_steps))
            if attention.use_rotary_embeddings
            else None
        )
        self.spectral_keys = self._rotate(keys, 0)
        self.spectral_values = attention._project(inputs, attention.W_V, attention.b_V)
        self.prefix_keys: Optional[Tensor] = None
        self.prefix_values: Optional[Tensor] = None

    def _rotate(self, projected: Tensor, position: int) -> Tensor:
        if self.factors is None:
            return projected
        return apply_rotary_position_embedding(projected, self.factors[position:])

    def _self_attention(self, x: Tensor, padding_mask: Tensor, position: int) -> Tensor:
        layer = self.block._causal_self_attention
        attention = layer.mha
        inputs = layer.query_input(x)
        query = self._rotate(
            attention._project(inputs, attention.W_Q, attention.b_Q), position
        )
        keys = self._rotate(
            attention._project(inputs, attention.W_K, attention.b_K), position
        )
        values = attention._project(inputs, attention.W_V, attention.b_V)
        if self.prefix_keys is None or self.prefix_values is None:
            shape = (
                keys.size(0),
                self.max_steps,
                attention.n_heads,
                attention.head_dim,
            )
            self.prefix_keys = keys.new_empty(shape)
            self.prefix_values = values.new_empty(shape)
        end = position + 1
        self.prefix_keys[:, position:end] = keys
        self.prefix_values[:, position:end] = values
        # The filled slice ends at this query, so no additional causal mask is needed.
        output = attention.attend_projected(
            query, self.prefix_keys[:, :end], self.prefix_values[:, :end], padding_mask
        )
        return layer.residual(x, output)

    def apply(self, x: Tensor, padding_mask: Tensor, position: int) -> Tensor:
        x = self._self_attention(x, padding_mask, position)
        cross = self.block._cross_attention
        attention = cross.mha
        query = attention._project(cross.query_input(x), attention.W_Q, attention.b_Q)
        query = self._rotate(query, position)
        # Samples for a target are contiguous. Fold them only after applying decoder positions.
        grouped = query.reshape(
            self.spectral_keys.size(0), -1, attention.n_heads, attention.head_dim
        )
        output = attention.attend_projected(
            grouped, self.spectral_keys, self.spectral_values, None
        )
        return self.block._feed_forward(cross.residual(x, output.reshape_as(x)))


class PositionDecoder:
    def __init__(
        self, model: "TransformerInverseDesigner", targets: Tensor, max_steps: int
    ) -> None:
        validate_kv_cache(model.kv_cache)
        self.model = model
        self.next_position = 0
        self.targets = targets
        self.max_steps = max_steps
        self.cache = list(self._project_spectrum()) if model.kv_cache else None

    def _project_spectrum(self) -> Iterator[DecoderBlockState]:
        context = self.model._encode_rta_context(
            self.model._normalize_rta_targets(self.targets)
        )
        for block in self.model.decoder_blocks:
            yield DecoderBlockState(block, context, self.max_steps)

    def _embed(self, materials: Tensor, thicknesses: Tensor, position: int) -> Tensor:
        current = slice(position, position + 1)
        x = self.model.layer_embedding(
            materials[:, current],
            self.model._normalize_thicknesses(thicknesses[:, current]),
            position_offset=position,
        )
        if self.model.position_embedding_type == "rope":
            return x
        return add_absolute_positions(x, self.model.positional_encoder.weight, position)

    def hidden(self, materials: Tensor, thicknesses: Tensor) -> Tensor:
        # Keep the same per-position operations and strides with or without reuse.
        # Rounding differences can compound through Fourier thickness feedback.
        last = materials.size(1) - 1
        if not 0 <= last < self.max_steps:
            raise ValueError("Prefix length must be between 1 and max_steps.")
        if self.cache is not None and last != self.next_position:
            raise ValueError(
                "Cached prefixes must start at length 1 and grow by one position."
            )
        start = 0 if self.cache is None else last
        inputs = [
            self._embed(materials, thicknesses, position)
            for position in range(start, last + 1)
        ]
        padding = (
            inputs[0]
            .new_zeros(materials.shape)
            .masked_fill(materials == self.model.padding_token_idx, -torch.inf)[
                :, None, None, :
            ]
        )
        # Without a cache each block's projections live only for this prefix.
        blocks = self._project_spectrum() if self.cache is None else self.cache
        for block in blocks:
            inputs = [
                block.apply(x, padding[..., : position + 1], position)
                for position, x in enumerate(inputs, start)
            ]
        self.next_position = last + 1
        return inputs[-1]
