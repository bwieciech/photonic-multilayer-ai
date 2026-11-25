import math
from typing import Optional, TypedDict

import torch
import einops
from torch import nn, Tensor


class HeadOutPatchSpec(TypedDict):
    head_index: int
    positions: Tensor
    replacement: Tensor


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        n_instances: Optional[int] = None,
        init_range: float = 0.02,
    ):
        super().__init__()
        assert (
            embed_dim % n_heads == 0
        ), "Embedding dimension must be divisible by number of heads"
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.n_instances = n_instances
        self.head_dim = head_dim = embed_dim // n_heads

        if n_instances is None:
            self.W_Q = nn.Parameter(torch.empty((n_heads, embed_dim, head_dim)))
            self.W_K = nn.Parameter(torch.empty((n_heads, embed_dim, head_dim)))
            self.W_V = nn.Parameter(torch.empty((n_heads, embed_dim, head_dim)))
            self.W_O = nn.Parameter(torch.empty((n_heads, head_dim, embed_dim)))
            self.b_Q = nn.Parameter(torch.zeros((n_heads, head_dim)))
            self.b_K = nn.Parameter(torch.zeros((n_heads, head_dim)))
            self.b_V = nn.Parameter(torch.zeros((n_heads, head_dim)))
            self.b_O = nn.Parameter(torch.zeros(embed_dim))
        else:
            self.W_Q = nn.Parameter(
                torch.empty((n_instances, n_heads, embed_dim, head_dim))
            )
            self.W_K = nn.Parameter(
                torch.empty((n_instances, n_heads, embed_dim, head_dim))
            )
            self.W_V = nn.Parameter(
                torch.empty((n_instances, n_heads, embed_dim, head_dim))
            )
            self.W_O = nn.Parameter(
                torch.empty((n_instances, n_heads, head_dim, embed_dim))
            )
            self.b_Q = nn.Parameter(torch.zeros((n_instances, n_heads, head_dim)))
            self.b_K = nn.Parameter(torch.zeros((n_instances, n_heads, head_dim)))
            self.b_V = nn.Parameter(torch.zeros((n_instances, n_heads, head_dim)))
            self.b_O = nn.Parameter(torch.zeros(n_instances, embed_dim))
        nn.init.normal_(self.W_Q, std=init_range)
        nn.init.normal_(self.W_K, std=init_range)
        nn.init.normal_(self.W_V, std=init_range)
        nn.init.normal_(self.W_O, std=init_range)
        self.capture_attention_pattern = False
        self.last_attention_pattern: Optional[Tensor] = None
        self.attention_pattern_override: Optional[Tensor] = None
        self.capture_head_tensors = False
        self.capture_value = False
        self.capture_attention_output = False
        self.capture_head_out = False
        self.last_value: Optional[Tensor] = None
        self.last_attention_output: Optional[Tensor] = None
        self.last_head_out: Optional[Tensor] = None
        self.value_override: Optional[Tensor] = None
        self.head_out_override: Optional[Tensor] = None
        self.head_out_patch_spec: Optional[HeadOutPatchSpec] = None

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        legacy_all = bool(self.capture_head_tensors) and not (
            bool(getattr(self, "capture_value", False))
            or bool(getattr(self, "capture_attention_output", False))
            or bool(getattr(self, "capture_head_out", False))
        )

        want_value = bool(self.capture_head_tensors) and (
            legacy_all or bool(getattr(self, "capture_value", False))
        )
        want_ov = bool(self.capture_head_tensors) and (
            legacy_all or bool(getattr(self, "capture_attention_output", False))
        )
        want_head_out_store = bool(self.capture_head_tensors) and (
            legacy_all or bool(getattr(self, "capture_head_out", False))
        )

        if not bool(want_value):
            self.last_value = None
        if not bool(want_ov):
            self.last_attention_output = None
        if not bool(want_head_out_store):
            self.last_head_out = None

        Q = (
            einops.einsum(
                query,
                self.W_Q,
                (
                    "batch pos embed_dim, n_heads embed_dim head_dim -> batch pos n_heads head_dim"
                    if self.n_instances is None
                    else "batch n_instances pos embed_dim, n_instances n_heads embed_dim head_dim -> batch pos n_instances n_heads head_dim"
                ),
            )
            + self.b_Q
        )
        K = (
            einops.einsum(
                key,
                self.W_K,
                (
                    "batch pos embed_dim, n_heads embed_dim head_dim -> batch pos n_heads head_dim"
                    if self.n_instances is None
                    else "batch n_instances pos embed_dim, n_instances n_heads embed_dim head_dim -> batch pos n_instances n_heads head_dim"
                ),
            )
            + self.b_K
        )
        V = (
            einops.einsum(
                value,
                self.W_V,
                (
                    "batch pos embed_dim, n_heads embed_dim head_dim -> batch pos n_heads head_dim"
                    if self.n_instances is None
                    else "batch n_instances pos embed_dim, n_instances n_heads embed_dim head_dim -> batch pos n_instances n_heads head_dim"
                ),
            )
            + self.b_V
        )
        if self.value_override is not None:
            if self.value_override.shape != V.shape:
                raise ValueError(
                    "value_override must have shape "
                    f"{tuple(V.shape)} (got {tuple(self.value_override.shape)})"
                )
            V = self.value_override

        QKT = einops.einsum(
            Q,
            K,
            (
                "batch pos_from n_heads head_dim, batch pos_to n_heads head_dim -> batch n_heads pos_from pos_to"
                if self.n_instances is None
                else "batch pos_from n_instances n_heads head_dim, batch pos_to n_instances n_heads head_dim -> batch n_instances n_heads pos_from pos_to"
            ),
        ) / math.sqrt(self.head_dim)

        logits = QKT + (torch.zeros_like(QKT) if attn_mask is None else attn_mask)
        O = torch.softmax(logits, dim=-1)
        if self.attention_pattern_override is not None:
            if self.attention_pattern_override.shape != O.shape:
                raise ValueError(
                    "attention_pattern_override must have shape "
                    f"{tuple(O.shape)} (got {tuple(self.attention_pattern_override.shape)})"
                )
            O = self.attention_pattern_override
        if self.capture_attention_pattern:
            self.last_attention_pattern = O.detach()

        OV = einops.einsum(
            O,
            V,
            (
                "batch n_heads pos_from pos_to, batch pos_to n_heads head_dim -> batch n_heads pos_from head_dim"
                if self.n_instances is None
                else "batch n_instances n_heads pos_from pos_to, batch pos_to n_instances n_heads head_dim -> batch n_instances n_heads pos_from head_dim"
            ),
        )

        need_per_head_out = (
            self.head_out_override is not None
            or self.head_out_patch_spec is not None
            or bool(want_head_out_store)
        )

        if need_per_head_out:
            head_out = einops.einsum(
                OV,
                self.W_O,
                (
                    "batch n_heads pos head_dim, n_heads head_dim embed_dim -> batch n_heads pos embed_dim"
                    if self.n_instances is None
                    else "batch n_instances n_heads pos head_dim, n_instances n_heads head_dim embed_dim -> batch n_instances n_heads pos embed_dim"
                ),
            )

            if self.head_out_override is not None:
                if self.head_out_override.shape != head_out.shape:
                    raise ValueError(
                        f"head_out_override has shape {tuple(self.head_out_override.shape)} "
                        f"but expected {tuple(head_out.shape)}"
                    )
                head_out = self.head_out_override

            spec = self.head_out_patch_spec
            if spec is not None:
                head_index = int(spec["head_index"])
                positions = spec["positions"]
                replacement = spec["replacement"]
                if not isinstance(positions, torch.Tensor):
                    raise TypeError("head_out_patch_spec.positions must be a Tensor.")
                if positions.ndim == 0:
                    positions = positions.view(1)
                elif positions.ndim != 1:
                    raise ValueError(
                        "head_out_patch_spec.positions must be a 1D tensor of indices "
                        f"(got shape {tuple(positions.shape)})"
                    )
                if positions.dtype not in (
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                ):
                    raise TypeError(
                        "head_out_patch_spec.positions must have an integer dtype."
                    )
                if not isinstance(replacement, torch.Tensor):
                    raise TypeError("head_out_patch_spec.replacement must be a Tensor.")

                positions = positions.to(device=head_out.device, dtype=torch.long)
                replacement = replacement.to(
                    device=head_out.device, dtype=head_out.dtype
                )
                if head_index < 0 or head_index >= int(head_out.shape[-3]):
                    raise ValueError(
                        f"head_out_patch_spec head_index out of bounds: {head_index}"
                    )

                pos_dim = -2
                if int(positions.numel()) == 0:
                    raise ValueError("head_out_patch_spec.positions must be non-empty.")
                pos_min = int(positions.min().item())
                pos_max = int(positions.max().item())
                if pos_min < 0 or pos_max >= int(head_out.shape[pos_dim]):
                    raise ValueError(
                        "head_out_patch_spec.positions out of bounds: "
                        f"min={pos_min}, max={pos_max}, "
                        f"dim_size={int(head_out.shape[pos_dim])}"
                    )

                if self.n_instances is None:
                    expected = (
                        int(head_out.shape[0]),
                        int(positions.numel()),
                        int(self.embed_dim),
                    )
                    if replacement.shape != expected:
                        raise ValueError(
                            "head_out_patch_spec.replacement must have shape "
                            f"{expected} (got {tuple(replacement.shape)})"
                        )
                    head_out[:, head_index, positions, :] = replacement
                else:
                    expected = (
                        int(head_out.shape[0]),
                        int(head_out.shape[1]),
                        int(positions.numel()),
                        int(self.embed_dim),
                    )
                    if replacement.shape != expected:
                        raise ValueError(
                            "head_out_patch_spec.replacement must have shape "
                            f"{expected} (got {tuple(replacement.shape)})"
                        )
                    head_out[:, :, head_index, positions, :] = replacement

            if bool(want_value):
                self.last_value = V.detach()
            if bool(want_ov):
                self.last_attention_output = OV.detach()
            if bool(want_head_out_store):
                self.last_head_out = head_out.detach()

            if self.n_instances is None:
                result = head_out.sum(dim=1) + self.b_O
                return result

            head_out_re = einops.rearrange(
                head_out,
                "batch n_instances n_heads pos embed_dim -> batch pos n_instances n_heads embed_dim",
            )
            result = head_out_re.sum(dim=3) + self.b_O
            return einops.rearrange(
                result,
                "batch pos n_instances embed_dim -> batch n_instances pos embed_dim",
            )

        result = (
            einops.einsum(
                OV,
                self.W_O,
                (
                    "batch n_heads pos head_dim, n_heads head_dim embed_dim -> batch pos embed_dim"
                    if self.n_instances is None
                    else "batch n_instances n_heads pos head_dim, n_instances n_heads head_dim embed_dim -> batch pos n_instances embed_dim"
                ),
            )
            + self.b_O
        )

        if bool(want_value):
            self.last_value = V.detach()
        if bool(want_ov):
            self.last_attention_output = OV.detach()

        if self.n_instances is not None:
            return einops.rearrange(
                result,
                "batch pos n_instances embed_dim -> batch n_instances pos embed_dim",
            )
        return result
