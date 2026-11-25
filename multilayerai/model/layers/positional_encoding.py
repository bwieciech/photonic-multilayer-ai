import math

import torch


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoding = self._encoding[: x.size(1)].to(device=x.device, dtype=x.dtype)
        return x + encoding
