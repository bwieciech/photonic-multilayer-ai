from typing import Any, Callable, Collection, Optional, Union

import einops
import torch
from collections import defaultdict

from multilayerai.activation import DEFAULT_ACTIVATION, get_activation_instance
from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    PositionEmbeddingType,
    TransformerNormStyle,
    resolve_transformer_norm_style,
)
from multilayerai.model.layers import Linear, Embedding
from multilayerai.model.layers.positional_encoding import (
    add_absolute_positions,
    build_absolute_position_encoding,
)
from multilayerai.model.transformer.blocks.encoder import EncoderBlock

DEFAULT_MAX_SEQ_LEN = 32


class TransformerRTAPredictor(torch.nn.Module):

    def __init__(
        self,
        num_tokens: int,
        embedding_size: int,
        padding_token_idx: int,
        num_heads: int,
        ff_hidden_dim: int,
        num_encoder_blocks: Union[int, Collection[int]],
        num_wavelengths: int,
        is_fanformer: bool = False,
        fan_p_ratio: float = DEFAULT_FAN_P_RATIO,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        activation: str = DEFAULT_ACTIVATION,
        use_layer_norm: bool = True,
        transformer_norm_style: Optional[TransformerNormStyle] = None,
        cache: bool = False,
        position_embedding_type: PositionEmbeddingType = "rope",
    ):
        super().__init__()

        self.padding_token_idx = padding_token_idx
        self.num_heads = num_heads
        self.embedding_size = embedding_size
        self.num_wavelengths = num_wavelengths
        self.position_embedding_type = position_embedding_type
        self.transformer_norm_style = resolve_transformer_norm_style(
            transformer_norm_style, is_fanformer, use_layer_norm
        )

        self._assert_input_valid(num_encoder_blocks)

        self.n_instances = (
            None if isinstance(num_encoder_blocks, int) else len(num_encoder_blocks)
        )
        self.material_embedder = Embedding(num_tokens, embedding_size, self.n_instances)
        self.thickness_embedder = Linear(1, embedding_size, self.n_instances)
        self.positional_embedder = build_absolute_position_encoding(
            position_embedding_type,
            max_seq_len,
            embedding_size,
            self.n_instances,
            learned_embedding_class=Embedding,
        )
        self.register_buffer("num_encoder_blocks", torch.tensor(num_encoder_blocks))

        if self.n_instances is None:
            self.encoder_blocks = torch.nn.ModuleList(
                [
                    EncoderBlock(
                        embedding_size,
                        embedding_size,
                        num_heads,
                        ff_hidden_dim,
                        activation,
                        is_fanformer,
                        fan_p_ratio,
                        use_layer_norm,
                        self.transformer_norm_style,
                        use_rotary_embeddings=position_embedding_type == "rope",
                    )
                    for _ in range(num_encoder_blocks)
                ]
            )
            self.instance_groups = None
        else:
            max_blocks = max(num_encoder_blocks)
            self.encoder_blocks = torch.nn.ModuleList()
            self.instance_groups = []
            for block_idx in range(max_blocks):
                active_mask = self.num_encoder_blocks > block_idx
                n_active = active_mask.sum().item()
                self.encoder_blocks.append(
                    EncoderBlock(
                        embedding_size,
                        embedding_size,
                        num_heads,
                        ff_hidden_dim,
                        activation,
                        is_fanformer,
                        fan_p_ratio,
                        use_layer_norm,
                        self.transformer_norm_style,
                        n_instances=n_active,
                        use_rotary_embeddings=position_embedding_type == "rope",
                    )
                )
                self.instance_groups.append(active_mask)

        self.output_head = torch.nn.Sequential(
            Linear(embedding_size, ff_hidden_dim, self.n_instances),
            get_activation_instance(activation),
            Linear(
                ff_hidden_dim, num_wavelengths * 3, self.n_instances
            ),  # Predict R, T, A for each wavelength
        )
        self.cache = cache
        if cache:
            self.cached_values = defaultdict(dict)
            self._register_hooks()

    @staticmethod
    def _assert_input_valid(
        num_encoder_blocks: Union[int, Collection[int]],
    ) -> None:
        if isinstance(num_encoder_blocks, Collection):
            num_blocks_list = list(num_encoder_blocks)
            if num_blocks_list != sorted(num_blocks_list):
                raise ValueError(
                    f"num_encoder_blocks must be sorted in ascending order, got {num_blocks_list}"
                )

    def forward(
        self, materials: torch.Tensor, thicknesses: torch.Tensor
    ) -> torch.Tensor:
        if self.cache:
            self.cached_values = defaultdict(dict)

        batch_size = materials.size(0)
        input_padding_mask = self._create_padding_mask(materials)

        if self.n_instances is not None:
            materials = einops.repeat(
                materials,
                "batch pos -> batch n_instances pos",
                n_instances=self.n_instances,
            )
            thicknesses = einops.repeat(
                thicknesses,
                "batch pos -> batch n_instances pos",
                n_instances=self.n_instances,
            )

        materials_embeddings = self.material_embedder(materials)
        thickness_embeddings = self.thickness_embedder(
            thicknesses.unsqueeze(-1).float()
        )
        x = materials_embeddings + thickness_embeddings
        if self.positional_embedder is not None:
            x = add_absolute_positions(x, self.positional_embedder.weight)

        if self.n_instances is None:
            for encoder_block in self.encoder_blocks:
                x = encoder_block(x, input_padding_mask)
        else:
            for encoder_block, active_mask in zip(
                self.encoder_blocks, self.instance_groups
            ):
                active_indices = torch.where(active_mask)[0]
                active_padding_mask = input_padding_mask
                if input_padding_mask.ndim == 5:
                    active_padding_mask = input_padding_mask[:, active_indices]
                elif input_padding_mask.ndim == 4:
                    active_padding_mask = input_padding_mask.unsqueeze(1)
                x[:, active_indices] = encoder_block(
                    x[:, active_indices], active_padding_mask
                )

        x = x.masked_fill((materials == self.padding_token_idx).unsqueeze(-1), 0).sum(
            dim=-2
        )
        rta_flat = self.output_head(x)
        output_shape = (
            (batch_size, self.num_wavelengths, 3)
            if self.n_instances is None
            else (batch_size, self.n_instances, self.num_wavelengths, 3)
        )
        x = rta_flat.view(output_shape)

        return torch.softmax(x, dim=-1)

    def _create_padding_mask(self, materials: torch.Tensor) -> torch.Tensor:
        input_padding_arr = torch.where(
            materials == self.padding_token_idx, -torch.inf, 0
        )
        mask = input_padding_arr.unsqueeze(1).expand(-1, input_padding_arr.size(1), -1)
        if self.n_instances is None:
            return einops.repeat(
                mask,
                "batch pos_from pos_to -> batch num_heads pos_from pos_to",
                num_heads=self.num_heads,
            )
        else:
            return einops.repeat(
                mask,
                "batch pos_from pos_to -> batch n_instances num_heads pos_from pos_to",
                n_instances=self.n_instances,
                num_heads=self.num_heads,
            )

    def _register_hooks(self) -> None:
        def get_hook(module_name: str) -> Callable[[torch.nn.Module, Any, Any], None]:
            def hook_fn(
                module: torch.nn.Module, input: torch.Tensor, output: Any
            ) -> None:
                self.cached_values["outputs"][module_name] = output

            return hook_fn

        named_modules = dict(self.named_modules())
        for module_name, module in self.named_modules():
            if not module_name:
                continue
            module.register_forward_hook(get_hook(module_name))
