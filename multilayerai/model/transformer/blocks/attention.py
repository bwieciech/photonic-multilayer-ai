from typing import Optional

import torch

from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    TransformerNormStyle,
    resolve_transformer_norm_style,
)
from multilayerai.model.layers import LayerNorm, MultiheadAttention
from multilayerai.model.layers.fan import AttentionFourierFeatures


class ResidualAttention(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        n_instances: Optional[int] = None,
        use_layer_norm: bool = True,
        transformer_norm_style: Optional[TransformerNormStyle] = None,
        *,
        is_fanformer: bool = False,
        fan_p_ratio: float = DEFAULT_FAN_P_RATIO,
        use_rotary_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.transformer_norm_style = resolve_transformer_norm_style(
            transformer_norm_style, is_fanformer, use_layer_norm
        )
        self.fourier_features = (
            AttentionFourierFeatures(embedding_size, fan_p_ratio, n_instances)
            if is_fanformer
            else None
        )
        self.mha = MultiheadAttention(
            embedding_size,
            num_heads,
            n_instances,
            bias=not is_fanformer,
            use_rotary_embeddings=use_rotary_embeddings,
        )
        self.layer_norm = (
            LayerNorm(embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )

    def _attend(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        query = self.query_input(x)
        key_value = query if context is None else self.features(context)
        attended = self.mha(
            query=query, key=key_value, value=key_value, attn_mask=attn_mask
        )
        return self.residual(x, attended)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fourier_features(x) if self.fourier_features is not None else x

    def query_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(
            self.layer_norm(x) if self.transformer_norm_style == "pre" else x
        )

    def residual(self, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        x = x + attended
        return self.layer_norm(x) if self.transformer_norm_style == "post" else x


class CrossAttention(ResidualAttention):
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._attend(x, context, attn_mask)


class GlobalSelfAttention(ResidualAttention):
    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return self._attend(x, None, attn_mask)


class CausalSelfAttention(ResidualAttention):
    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        causal_mask = torch.nn.Transformer.generate_square_subsequent_mask(
            x.size(-2), device=x.device, dtype=x.dtype
        )
        return self._attend(x, None, causal_mask + padding_mask.to(x))
