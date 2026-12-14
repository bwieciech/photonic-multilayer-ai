import math
from enum import IntEnum

import torch
from torch import Tensor, nn

from multilayerai.activation import get_activation_instance
from multilayerai.configuration.transformer_architecture import (
    validate_num_thickness_frequencies,
)
from multilayerai.model.layers.linear import Linear


class LayerRole(IntEnum):
    SPECIAL = 0
    INCIDENT = 1
    LAYER = 2
    SUBSTRATE = 3


class LayerTokenEmbedding(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        embedding_size: int,
        num_thickness_frequencies: int,
        activation: str,
        padding_idx: int,
        start_of_structure_idx: int,
        end_of_structure_idx: int,
        air_material_idx: int,
    ) -> None:
        super().__init__()
        validate_num_thickness_frequencies(num_thickness_frequencies)
        self.padding_idx = padding_idx
        self.start_of_structure_idx = start_of_structure_idx
        self.end_of_structure_idx = end_of_structure_idx
        self.air_material_idx = air_material_idx
        self.register_buffer(
            "frequency_exponents",
            torch.arange(num_thickness_frequencies),
            persistent=False,
        )
        num_thickness_features = 2 * num_thickness_frequencies + 1
        self.material_embeddings = nn.Embedding(num_tokens, embedding_size)
        self.role_embeddings = nn.Embedding(len(LayerRole), embedding_size)
        self.material_scales = nn.Embedding(num_tokens, num_thickness_features)
        nn.init.normal_(self.material_embeddings.weight, std=0.02)
        nn.init.normal_(self.role_embeddings.weight, std=0.02)
        nn.init.normal_(self.material_scales.weight, mean=1.0, std=0.02)
        self.token_projection = nn.Sequential(
            Linear(2 * embedding_size + num_thickness_features, embedding_size),
            get_activation_instance(activation),
        )

    def fourier_features(self, normalized_thicknesses: Tensor) -> Tensor:
        scalar = normalized_thicknesses.unsqueeze(-1).to(
            torch.promote_types(normalized_thicknesses.dtype, torch.float32)
        )
        # Reducing to a single cycle keeps integer-cycle endpoints exact at every frequency.
        phases = math.tau * torch.ldexp(scalar, self.frequency_exponents).frac()
        pairs = torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(-2)
        return torch.cat((scalar, pairs), dim=-1)

    def layer_roles(self, materials: Tensor, position_offset: int = 0) -> Tensor:
        positions = (
            torch.arange(materials.size(1), device=materials.device) + position_offset
        )
        roles = torch.full_like(materials, LayerRole.LAYER)
        # Non-Air tokens share a causal embedding whether or not EOS follows.
        is_air = materials == self.air_material_idx
        roles = roles.masked_fill(is_air & (positions == 1), LayerRole.INCIDENT)
        roles = roles.masked_fill(is_air & (positions >= 2), LayerRole.SUBSTRATE)
        special = (
            (materials == self.padding_idx)
            | (materials == self.start_of_structure_idx)
            | (materials == self.end_of_structure_idx)
        )
        return roles.masked_fill(special, LayerRole.SPECIAL)

    def forward(
        self,
        materials: Tensor,
        normalized_thicknesses: Tensor,
        *,
        position_offset: int = 0,
    ) -> Tensor:
        roles = (
            self.layer_roles(materials, position_offset)
            if position_offset
            else self.layer_roles(materials)
        )
        has_thickness = roles == LayerRole.LAYER
        features = self.fourier_features(
            normalized_thicknesses.masked_fill(~has_thickness, 0.0)
        )
        scales = self.material_scales(materials)
        scaled_thickness = scales * features.to(scales.dtype)
        components = torch.cat(
            (
                self.material_embeddings(materials),
                self.role_embeddings(roles),
                scaled_thickness.masked_fill(~has_thickness.unsqueeze(-1), 0.0),
            ),
            dim=-1,
        )
        return self.token_projection(components)
