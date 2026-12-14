import math
from typing import Optional

import torch

from multilayerai.configuration.transformer_architecture import (
    PositionEmbeddingType,
    validate_position_embedding_type,
)
from multilayerai.model.layers.embedding import Embedding


def add_absolute_positions(
    x: torch.Tensor, table: torch.Tensor, position_offset: int = 0
) -> torch.Tensor:
    length = position_offset + x.size(-2)
    if length > table.size(-2):
        raise ValueError(
            f"Sequence length {length} exceeds positional capacity {table.size(-2)}."
        )
    return x + table[..., position_offset:length, :].to(x)


class LearnedAbsolutePositionalEncoding(Embedding):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return add_absolute_positions(x, self.weight)


class SinusoidalPositionalEncoding(torch.nn.Module):
    def __init__(self, max_sequence_len: int, embedding_size: int) -> None:
        super().__init__()
        encoding = torch.zeros(max_sequence_len, embedding_size, dtype=torch.float32)
        position = torch.arange(max_sequence_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_size, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_size)
        )
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(
            position * (div_term if embedding_size % 2 == 0 else div_term[:-1])
        )
        self.register_buffer("_encoding", encoding)

    @property
    def weight(self) -> torch.Tensor:
        return self._encoding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return add_absolute_positions(x, self.weight)


def build_absolute_position_encoding(
    position_embedding_type: PositionEmbeddingType,
    sequence_length: int,
    embedding_size: int,
    n_instances: Optional[int] = None,
    *,
    learned_embedding_class: type[Embedding] = LearnedAbsolutePositionalEncoding,
) -> Optional[Embedding | SinusoidalPositionalEncoding]:
    validate_position_embedding_type(position_embedding_type)
    if position_embedding_type == "learned_absolute":
        return learned_embedding_class(sequence_length, embedding_size, n_instances)
    if position_embedding_type == "sinusoidal":
        return SinusoidalPositionalEncoding(sequence_length, embedding_size)
    return None
