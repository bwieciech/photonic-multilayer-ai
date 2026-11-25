from typing import Literal, Optional

import torch

from multilayerai.model.layers import LayerNorm, MultiheadAttention


class CrossAttention(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        n_instances: Optional[int] = None,
        use_layer_norm: bool = True,
        transformer_norm_style: Literal["post", "pre"] = "post",
    ):
        super().__init__()
        self.mha = MultiheadAttention(embedding_size, num_heads, n_instances)
        self.layer_norm = (
            LayerNorm(embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )
        self.transformer_norm_style = transformer_norm_style

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        x_input = x
        if self.transformer_norm_style == "pre":
            x = self.layer_norm(x)
            x = self.mha(query=x, key=context, value=context, attn_mask=attn_mask)
            return torch.add(x, x_input)
        if self.transformer_norm_style == "post":
            x = self.mha(query=x, key=context, value=context, attn_mask=attn_mask)
            x = torch.add(x, x_input)
            return self.layer_norm(x)
        raise ValueError(
            f"Unsupported transformer_norm_style: {self.transformer_norm_style}"
        )


class GlobalSelfAttention(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        n_instances: Optional[int] = None,
        use_layer_norm: bool = True,
        transformer_norm_style: Literal["post", "pre"] = "post",
    ):
        super().__init__()
        self.mha = MultiheadAttention(embedding_size, num_heads, n_instances)
        self.layer_norm = (
            LayerNorm(embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )
        self.transformer_norm_style = transformer_norm_style

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor):
        x_input = x
        if self.transformer_norm_style == "pre":
            x = self.layer_norm(x)
            x = self.mha(query=x, key=x, value=x, attn_mask=attn_mask)
            return torch.add(x, x_input)
        if self.transformer_norm_style == "post":
            x = self.mha(query=x, key=x, value=x, attn_mask=attn_mask)
            x = torch.add(x, x_input)
            return self.layer_norm(x)
        raise ValueError(
            f"Unsupported transformer_norm_style: {self.transformer_norm_style}"
        )


class CausalSelfAttention(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        n_instances: Optional[int] = None,
        use_layer_norm: bool = True,
        transformer_norm_style: Literal["post", "pre"] = "post",
    ):
        super().__init__()
        self.mha = MultiheadAttention(embedding_size, num_heads, n_instances)
        self.layer_norm = (
            LayerNorm(embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )
        self.transformer_norm_style = transformer_norm_style

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor):
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(x.size(-2)).to(
            x.device
        ) + padding_mask.to(x.device)
        x_input = x
        if self.transformer_norm_style == "pre":
            x = self.layer_norm(x)
            x = self.mha(query=x, key=x, value=x, attn_mask=attn_mask)
            return torch.add(x, x_input)
        if self.transformer_norm_style == "post":
            x = self.mha(query=x, key=x, value=x, attn_mask=attn_mask)
            x = torch.add(x, x_input)
            return self.layer_norm(x)
        raise ValueError(
            f"Unsupported transformer_norm_style: {self.transformer_norm_style}"
        )
