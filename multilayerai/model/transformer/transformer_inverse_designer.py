import math
from typing import Any, List, Optional, Tuple, Union

import einops
import torch
import torch.nn.functional as torch_functional
from torch import Tensor
from numpy.typing import NDArray

from multilayerai.activation import DEFAULT_ACTIVATION, get_activation_instance
from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    DEFAULT_NUM_THICKNESS_FREQUENCIES,
    PositionEmbeddingType,
    TransformerNormStyle,
    resolve_transformer_norm_style,
    validate_kv_cache,
)
from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.model.layers import Linear
from multilayerai.model.layers.layer_token_embedding import LayerTokenEmbedding
from multilayerai.model.layers.positional_encoding import (
    build_absolute_position_encoding,
)
from multilayerai.model.transformer.blocks.decoder import DecoderBlock
from multilayerai.model.transformer.blocks.encoder import EncoderBlock
from multilayerai.model.transformer.decode_cache import (
    PositionDecoder,
    requires_full_prefix_forward,
)
from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_decode_step_action_mask,
    build_inverse_designer_action_mask,
    build_material_role_mask,
)


class TransformerInverseDesigner(AbstractInverseDesigner):
    thin_film_mask: Tensor
    substrate_mask: Tensor

    @staticmethod
    def _validate_rta_encoder_configuration(
        embedding_size: int,
        num_encoder_blocks: Optional[int],
        encoder_num_heads: Optional[int],
        encoder_ff_hidden_dim: Optional[int],
    ) -> Tuple[int, Optional[int], Optional[int]]:
        validated_num_encoder_blocks = num_encoder_blocks or 0
        if validated_num_encoder_blocks < 0:
            raise ValueError("num_encoder_blocks must be >= 0.")
        if validated_num_encoder_blocks == 0:
            return validated_num_encoder_blocks, None, None
        if encoder_num_heads is None or encoder_num_heads <= 0:
            raise ValueError("encoder_num_heads must be > 0 when encoder is enabled.")
        if encoder_ff_hidden_dim is None or encoder_ff_hidden_dim <= 0:
            raise ValueError(
                "encoder_ff_hidden_dim must be > 0 when encoder is enabled."
            )
        if embedding_size % encoder_num_heads != 0:
            raise ValueError("embedding_size must be divisible by encoder_num_heads.")
        return (
            int(validated_num_encoder_blocks),
            int(encoder_num_heads),
            int(encoder_ff_hidden_dim),
        )

    def __init__(
        self,
        num_tokens: int,
        embedding_size: int,
        padding_token_idx: int,
        start_of_structure_token_idx: int,
        end_of_structure_idx: int,
        air_material_idx: int,
        decoder_num_heads: int,
        decoder_ff_hidden_dim: int,
        num_decoder_blocks: int,
        num_wavelengths: int,
        rta_mean: Union[Tensor, NDArray[Any]],
        rta_std: Union[Tensor, NDArray[Any]],
        t_min_um: float,
        t_max_um: float,
        max_seq_len: int = 32,
        activation: str = DEFAULT_ACTIVATION,
        use_layer_norm: bool = True,
        transformer_norm_style: Optional[TransformerNormStyle] = None,
        num_encoder_blocks: Optional[int] = 0,
        encoder_num_heads: Optional[int] = None,
        encoder_ff_hidden_dim: Optional[int] = None,
        is_fanformer: bool = False,
        fan_p_ratio: float = DEFAULT_FAN_P_RATIO,
        position_embedding_type: PositionEmbeddingType = "rope",
        num_thickness_frequencies: int = DEFAULT_NUM_THICKNESS_FREQUENCIES,
        thin_film_indices: Optional[List[int]] = None,
        substrate_indices: Optional[List[int]] = None,
        kv_cache: bool = True,
    ) -> None:
        super().__init__()

        validate_kv_cache(kv_cache)
        self.kv_cache = kv_cache
        self.num_tokens = num_tokens
        self.padding_token_idx = padding_token_idx
        self.start_of_structure_token_idx = start_of_structure_token_idx
        self.end_of_structure_idx = end_of_structure_idx
        self.air_material_idx = air_material_idx
        special_indices = {
            padding_token_idx,
            start_of_structure_token_idx,
            end_of_structure_idx,
        }
        self.thin_film_mask = build_material_role_mask(
            thin_film_indices,
            num_tokens,
            special_indices | {air_material_idx},
            "thin_film_indices",
        )
        self.substrate_mask = build_material_role_mask(
            substrate_indices,
            num_tokens,
            special_indices,
            "substrate_indices",
        )
        self.decoder_num_heads = decoder_num_heads
        self.decoder_ff_hidden_dim = decoder_ff_hidden_dim
        self.embedding_size = embedding_size
        self.max_seq_len = max_seq_len
        self.position_embedding_type = position_embedding_type
        self.transformer_norm_style = resolve_transformer_norm_style(
            transformer_norm_style, is_fanformer, use_layer_norm
        )
        self.register_buffer("rta_mean", torch.as_tensor(rta_mean, dtype=torch.float32))
        self.register_buffer("rta_std", torch.as_tensor(rta_std, dtype=torch.float32))
        self.register_buffer("t_min_um", torch.as_tensor(t_min_um, dtype=torch.float32))
        self.register_buffer("t_max_um", torch.as_tensor(t_max_um, dtype=torch.float32))
        if not 0.0 < float(self.t_max_um - self.t_min_um) < math.inf:
            raise ValueError(
                "The thickness bounds must define a finite, positive range."
            )
        self.mu_minimum_epsilon: float = 1e-6
        self.kappa_floor: float = 1e-3
        self.kappa_maximum: float = math.exp(10.0)
        self.normalization_epsilon: float = 1e-8
        self.normalized_thickness_epsilon: float = 1e-6

        self.rta_encoder = Linear(3, embedding_size)
        self.rta_positional_encoder = (
            build_absolute_position_encoding(
                position_embedding_type, num_wavelengths, 3
            )
            or torch.nn.Identity()
        )
        (
            self.num_encoder_blocks,
            self.encoder_num_heads,
            self.encoder_ff_hidden_dim,
        ) = self._validate_rta_encoder_configuration(
            embedding_size=embedding_size,
            num_encoder_blocks=num_encoder_blocks,
            encoder_num_heads=encoder_num_heads,
            encoder_ff_hidden_dim=encoder_ff_hidden_dim,
        )
        if self.num_encoder_blocks == 0:
            self.rta_encoder_blocks = torch.nn.ModuleList()
        else:
            self.rta_encoder_blocks = torch.nn.ModuleList(
                [
                    EncoderBlock(
                        embedding_size,
                        embedding_size,
                        self.encoder_num_heads,
                        self.encoder_ff_hidden_dim,
                        activation,
                        is_fanformer,
                        fan_p_ratio,
                        use_layer_norm,
                        self.transformer_norm_style,
                        use_rotary_embeddings=position_embedding_type == "rope",
                    )
                    for _ in range(self.num_encoder_blocks)
                ]
            )

        self.layer_embedding = LayerTokenEmbedding(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            num_thickness_frequencies=num_thickness_frequencies,
            activation=activation,
            padding_idx=padding_token_idx,
            start_of_structure_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
        )
        self.positional_encoder = (
            build_absolute_position_encoding(
                position_embedding_type, max_seq_len, embedding_size
            )
            or torch.nn.Identity()
        )

        self.decoder_blocks = torch.nn.ModuleList(
            [
                DecoderBlock(
                    embedding_size,
                    embedding_size,
                    decoder_num_heads,
                    decoder_ff_hidden_dim,
                    activation,
                    is_fanformer,
                    fan_p_ratio,
                    use_layer_norm,
                    self.transformer_norm_style,
                    use_rotary_embeddings=position_embedding_type == "rope",
                )
                for _ in range(num_decoder_blocks)
            ]
        )

        self.material_output_head = torch.nn.Sequential(
            Linear(embedding_size, decoder_ff_hidden_dim),
            get_activation_instance(activation),
            Linear(decoder_ff_hidden_dim, num_tokens),
        )

        self.thickness_output_head = torch.nn.Sequential(
            Linear(embedding_size, decoder_ff_hidden_dim),
            get_activation_instance(activation),
            Linear(
                decoder_ff_hidden_dim, 2 * num_tokens
            ),  # Beta distribution params for each material
        )
        self.value_head = torch.nn.Sequential(
            Linear(embedding_size, decoder_ff_hidden_dim),
            get_activation_instance(activation),
            Linear(decoder_ff_hidden_dim, 1),
        )

    def forward(
        self,
        rta_targets: Tensor,
        current_materials: Tensor,
        current_thicknesses: Tensor,
        action_mask: Optional[Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        normalized_rta_targets = self._normalize_rta_targets(rta_targets)
        context = self._encode_rta_context(normalized_rta_targets)
        x = self.positional_encoder(
            self.layer_embedding(
                current_materials, self._normalize_thicknesses(current_thicknesses)
            )
        )

        padding_attn_mask = self._create_padding_mask(current_materials)
        for decoder_block in self.decoder_blocks:
            x = decoder_block(x, context, padding_attn_mask)

        return self._predictions(x, current_materials, min_eos_step, action_mask)

    _cache_compatible_forward = forward

    def supports_position_decoding(self) -> bool:
        validate_kv_cache(self.kv_cache)
        return (
            self.forward == self._cache_compatible_forward
            and TransformerInverseDesigner.forward
            is TransformerInverseDesigner._cache_compatible_forward
            and self._mask_material_logits == self._cache_compatible_material_mask
            and self._create_padding_mask == self._cache_compatible_padding_mask
            and not requires_full_prefix_forward(self)
        )

    def uses_kv_cache(self) -> bool:
        return self.supports_position_decoding() and self.kv_cache

    def _predictions(
        self,
        x: Tensor,
        current_materials: Tensor,
        min_eos_step: int,
        action_mask: Optional[Tensor],
        incremental: bool = False,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = x.shape[:2]
        logits = self.material_output_head(x)
        if incremental:
            allowed = build_inverse_designer_decode_step_action_mask(
                current_materials.size(1) - 1,
                current_materials[:, -1],
                self.num_tokens,
                self.padding_token_idx,
                self.start_of_structure_token_idx,
                self.end_of_structure_idx,
                self.air_material_idx,
                min_eos_step,
                torch.bool,
                thin_film_mask=self.thin_film_mask,
                substrate_mask=self.substrate_mask,
            )
            material_logits = logits.masked_fill(~allowed[:, None], -torch.inf)
        else:
            material_logits = self._mask_material_logits(
                logits, current_materials, min_eos_step, action_mask
            )

        thick_raw = self.thickness_output_head(x).view(
            batch_size, seq_len, self.num_tokens, 2
        )
        thickness_mu, thickness_kappa = self._map_thickness_head_outputs(thick_raw)
        value = self.value_head(x)
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
            batch_size=[batch_size, seq_len],
        )

    def _mask_material_logits(
        self,
        logits: Tensor,
        current_materials: Tensor,
        min_eos_step: int,
        action_mask: Optional[Tensor],
    ) -> Tensor:
        allowed = build_inverse_designer_action_mask(
            current_materials,
            self.num_tokens,
            self.padding_token_idx,
            self.start_of_structure_token_idx,
            self.end_of_structure_idx,
            self.air_material_idx,
            min_eos_step,
            torch.bool,
            thin_film_mask=self.thin_film_mask,
            substrate_mask=self.substrate_mask,
        )
        if action_mask is not None:
            if action_mask.ndim == 2:
                action_mask = action_mask.unsqueeze(1)
            allowed &= action_mask != 0
        return logits.masked_fill(~allowed, -torch.inf)

    _cache_compatible_material_mask = _mask_material_logits

    def _position_predictions(
        self,
        decoder: PositionDecoder,
        materials: Tensor,
        thicknesses: Tensor,
        min_eos_step: int,
    ) -> InverseDesignerStepOutput:
        x = decoder.hidden(materials, thicknesses)
        return self._predictions(x, materials, min_eos_step, None, incremental=True)

    @torch.no_grad()
    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        if min_eos_step < 0:
            raise ValueError("min_eos_step must be >= 0.")
        if greedy:
            num_samples = 1
        batch_size = int(rta_targets.shape[0])
        device = rta_targets.device
        total_samples = batch_size * num_samples
        (
            current_materials,
            current_thicknesses,
            materials_out,
            thicknesses_state_out,
            log_prob_mat_out,
            log_prob_thick_state_out,
            entropy_mat_out,
            entropy_thick_expected_out,
            eos_positions,
            finished,
        ) = self._initialize_decode_buffers(total_samples, max_steps, device)
        decoder = None
        if self.supports_position_decoding():
            if max_steps and total_samples:
                decoder = PositionDecoder(self, rta_targets, max_steps)
        else:
            rta_targets = self._expand_targets(rta_targets, num_samples)
        for step_idx in range(max_steps):
            if finished.all():
                break
            (
                sampled_materials,
                thickness_values,
                step_log_prob_mat,
                log_prob_thick_state,
                entropy_mat,
                entropy_thick_expected,
                eos_mask,
                active_mask,
            ) = self._decode_step_outputs(
                rta_targets=rta_targets,
                decoder=decoder,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                step_idx=step_idx,
                greedy=greedy,
                min_eos_step=min_eos_step,
                finished=finished,
            )
            self._store_decode_step_outputs(
                materials_out=materials_out,
                thicknesses_state_out=thicknesses_state_out,
                log_prob_mat_out=log_prob_mat_out,
                log_prob_thick_state_out=log_prob_thick_state_out,
                entropy_mat_out=entropy_mat_out,
                entropy_thick_expected_out=entropy_thick_expected_out,
                step_idx=step_idx,
                sampled_materials=sampled_materials,
                thickness_values=thickness_values,
                log_prob_mat=step_log_prob_mat,
                log_prob_thick=log_prob_thick_state,
                entropy_mat=entropy_mat,
                entropy_thick=entropy_thick_expected,
            )
            current_materials, current_thicknesses = self._append_decode_state(
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                sampled_materials=sampled_materials,
                thickness_values=thickness_values,
                active_mask=active_mask,
            )

            if eos_mask.any():
                eos_positions = torch.where(
                    eos_mask, torch.full_like(eos_positions, step_idx), eos_positions
                )
            finished = finished | eos_mask

        return self._finalize_decode_outputs(
            batch_size=batch_size,
            num_samples=num_samples,
            max_steps=max_steps,
            device=device,
            materials_out=materials_out,
            thicknesses_state_out=thicknesses_state_out,
            log_prob_mat_out=log_prob_mat_out,
            log_prob_thick_state_out=log_prob_thick_state_out,
            entropy_mat_out=entropy_mat_out,
            entropy_thick_expected_out=entropy_thick_expected_out,
            eos_positions=eos_positions,
        )

    def _expand_targets(self, rta_targets: Tensor, num_samples: int) -> Tensor:
        batch_size = int(rta_targets.shape[0])
        expanded = rta_targets.unsqueeze(1).expand(
            batch_size, num_samples, *rta_targets.shape[1:]
        )
        return expanded.reshape(batch_size * num_samples, *rta_targets.shape[1:])

    def _initialize_decode_buffers(
        self, total_samples: int, max_steps: int, device: torch.device
    ) -> Tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        current_materials = torch.full(
            (total_samples, 1),
            self.start_of_structure_token_idx,
            dtype=torch.long,
            device=device,
        )
        boundary_thickness = ((self.t_min_um + self.t_max_um) * 0.5).to(device=device)
        current_thicknesses = (
            torch.ones((total_samples, 1), dtype=torch.float32, device=device)
            * boundary_thickness
        )
        materials_out = torch.full(
            (total_samples, max_steps),
            self.padding_token_idx,
            dtype=torch.long,
            device=device,
        )
        thicknesses_state_out = torch.zeros(
            (total_samples, max_steps), dtype=torch.float32, device=device
        )
        log_prob_mat_out = torch.zeros(
            (total_samples, max_steps), dtype=torch.float32, device=device
        )
        log_prob_thick_state_out = torch.zeros(
            (total_samples, max_steps), dtype=torch.float32, device=device
        )
        entropy_mat_out = torch.zeros(
            (total_samples, max_steps), dtype=torch.float32, device=device
        )
        entropy_thick_expected_out = torch.zeros(
            (total_samples, max_steps), dtype=torch.float32, device=device
        )
        eos_positions = torch.full(
            (total_samples,), -1, dtype=torch.long, device=device
        )
        finished = torch.zeros((total_samples,), dtype=torch.bool, device=device)
        return (
            current_materials,
            current_thicknesses,
            materials_out,
            thicknesses_state_out,
            log_prob_mat_out,
            log_prob_thick_state_out,
            entropy_mat_out,
            entropy_thick_expected_out,
            eos_positions,
            finished,
        )

    def _decode_step_outputs(
        self,
        rta_targets: Tensor,
        current_materials: Tensor,
        current_thicknesses: Tensor,
        step_idx: int,
        greedy: bool,
        min_eos_step: int,
        finished: Tensor,
        decoder: Optional[PositionDecoder] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        if decoder is None:
            step_output = self(
                rta_targets=rta_targets,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                min_eos_step=min_eos_step,
            )
        else:
            step_output = self._position_predictions(
                decoder, current_materials, current_thicknesses, min_eos_step
            )
        step_logits = step_output.material_logits[:, -1, :]
        (
            sampled_materials,
            step_log_prob_mat,
            entropy_mat,
            probs,
            active_mask,
        ) = self._sample_material_step(step_logits, finished, greedy)
        thickness_values, log_prob_thick, entropy_thick = self._sample_thickness_step(
            step_output=step_output,
            sampled_materials=sampled_materials,
            probs=probs,
            step_idx=step_idx,
            greedy=greedy,
            active_mask=active_mask,
        )
        eos_mask = active_mask & (sampled_materials == self.end_of_structure_idx)
        return (
            sampled_materials,
            thickness_values,
            step_log_prob_mat,
            log_prob_thick,
            entropy_mat,
            entropy_thick,
            eos_mask,
            active_mask,
        )

    def _sample_material_step(
        self, step_logits: Tensor, finished: Tensor, greedy: bool
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        log_probs, probs, entropy_mat = self._compute_material_distribution_stats(
            step_logits
        )
        sampled_materials = self._sample_material_indices(step_logits, greedy)
        active_mask = ~finished
        sampled_materials = torch.where(
            active_mask,
            sampled_materials,
            torch.full_like(sampled_materials, self.padding_token_idx),
        )
        step_log_prob_mat = log_probs.gather(
            -1, sampled_materials.unsqueeze(-1)
        ).squeeze(-1)
        step_log_prob_mat = torch.where(
            active_mask, step_log_prob_mat, torch.zeros_like(step_log_prob_mat)
        )
        entropy_mat = torch.where(
            active_mask, entropy_mat, torch.zeros_like(entropy_mat)
        )
        return sampled_materials, step_log_prob_mat, entropy_mat, probs, active_mask

    def _sample_thickness_step(
        self,
        step_output: InverseDesignerStepOutput,
        sampled_materials: Tensor,
        probs: Tensor,
        step_idx: int,
        greedy: bool,
        active_mask: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        thickness_mu = self._gather_params(
            step_output.thickness_mu[:, -1, :], sampled_materials
        )
        thickness_kappa = self._gather_params(
            step_output.thickness_kappa[:, -1, :], sampled_materials
        )
        thickness_values, log_prob_thick = self._sample_thickness_values(
            thickness_mu, thickness_kappa, greedy
        )
        thickness_token_mask = self._build_thickness_token_mask(
            step_idx, probs.shape, probs.device, probs.dtype
        )
        thickness_entropy = self._compute_expected_thickness_entropy(
            thickness_mu_all=step_output.thickness_mu[:, -1, :],
            thickness_kappa_all=step_output.thickness_kappa[:, -1, :],
            probs=probs,
            thickness_token_mask=thickness_token_mask,
        )
        is_special = (
            (sampled_materials == self.start_of_structure_token_idx)
            | (sampled_materials == self.end_of_structure_idx)
            | (sampled_materials == self.padding_token_idx)
        )
        thickness_mask = active_mask & ~is_special
        if step_idx == 0:
            boundary_thickness = ((self.t_min_um + self.t_max_um) * 0.5).to(
                device=thickness_values.device
            )
            thickness_values = torch.where(
                active_mask,
                torch.ones_like(thickness_values) * boundary_thickness,
                torch.zeros_like(thickness_values),
            )
            log_prob_thick = torch.zeros_like(log_prob_thick)
        else:
            thickness_values = torch.where(
                thickness_mask, thickness_values, torch.zeros_like(thickness_values)
            )
            log_prob_thick = torch.where(
                thickness_mask, log_prob_thick, torch.zeros_like(log_prob_thick)
            )
        entropy_thick = torch.where(
            active_mask, thickness_entropy, torch.zeros_like(thickness_entropy)
        )
        return thickness_values, log_prob_thick, entropy_thick

    def _store_decode_step_outputs(
        self,
        materials_out: Tensor,
        thicknesses_state_out: Tensor,
        log_prob_mat_out: Tensor,
        log_prob_thick_state_out: Tensor,
        entropy_mat_out: Tensor,
        entropy_thick_expected_out: Tensor,
        step_idx: int,
        sampled_materials: Tensor,
        thickness_values: Tensor,
        log_prob_mat: Tensor,
        log_prob_thick: Tensor,
        entropy_mat: Tensor,
        entropy_thick: Tensor,
    ) -> None:
        materials_out[:, step_idx] = sampled_materials
        thicknesses_state_out[:, step_idx] = thickness_values
        log_prob_mat_out[:, step_idx] = log_prob_mat
        log_prob_thick_state_out[:, step_idx] = log_prob_thick
        entropy_mat_out[:, step_idx] = entropy_mat
        entropy_thick_expected_out[:, step_idx] = entropy_thick

    def _append_decode_state(
        self,
        current_materials: Tensor,
        current_thicknesses: Tensor,
        sampled_materials: Tensor,
        thickness_values: Tensor,
        active_mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        next_materials = torch.where(
            active_mask,
            sampled_materials,
            torch.full_like(sampled_materials, self.padding_token_idx),
        )
        next_thicknesses = torch.where(
            active_mask, thickness_values, torch.zeros_like(thickness_values)
        )
        current_materials = torch.cat(
            [current_materials, next_materials.unsqueeze(-1)], dim=1
        )
        current_thicknesses = torch.cat(
            [current_thicknesses, next_thicknesses.unsqueeze(-1)], dim=1
        )
        return current_materials, current_thicknesses

    def _finalize_decode_outputs(
        self,
        batch_size: int,
        num_samples: int,
        max_steps: int,
        device: torch.device,
        materials_out: Tensor,
        thicknesses_state_out: Tensor,
        log_prob_mat_out: Tensor,
        log_prob_thick_state_out: Tensor,
        entropy_mat_out: Tensor,
        entropy_thick_expected_out: Tensor,
        eos_positions: Tensor,
    ) -> InverseDesignerDecodeOutput:
        step_positions = torch.arange(max_steps, device=device).unsqueeze(0)
        has_eos = eos_positions >= 0
        valid_steps = step_positions <= eos_positions.unsqueeze(1)
        sequence_ok = self._compute_sequence_validity_mask(materials_out, eos_positions)
        is_valid_out = valid_steps & has_eos.unsqueeze(1) & sequence_ok.unsqueeze(1)
        state_step_mask = materials_out != self.padding_token_idx

        log_prob_thick_state_out = torch.where(
            state_step_mask,
            log_prob_thick_state_out,
            torch.zeros_like(log_prob_thick_state_out),
        )
        entropy_thick_expected_out = torch.where(
            state_step_mask,
            entropy_thick_expected_out,
            torch.zeros_like(entropy_thick_expected_out),
        )
        entropy_mat_out = torch.where(
            state_step_mask, entropy_mat_out, torch.zeros_like(entropy_mat_out)
        )
        log_prob_mat_out = torch.where(
            state_step_mask, log_prob_mat_out, torch.zeros_like(log_prob_mat_out)
        )

        thick_relevant = self._compute_thickness_relevance_mask(
            materials_out, eos_positions
        )
        thick_relevant = thick_relevant & sequence_ok.unsqueeze(1)
        thicknesses_out = torch.where(
            thick_relevant,
            thicknesses_state_out,
            torch.zeros_like(thicknesses_state_out),
        )
        log_prob_thick_out = torch.where(
            thick_relevant,
            log_prob_thick_state_out,
            torch.zeros_like(log_prob_thick_state_out),
        )
        entropy_thick_out = torch.where(
            thick_relevant,
            entropy_thick_expected_out,
            torch.zeros_like(entropy_thick_expected_out),
        )
        entropy_out = entropy_mat_out + entropy_thick_out
        entropy_state_out = entropy_mat_out + entropy_thick_expected_out

        materials_out = materials_out.view(batch_size, num_samples, max_steps)
        thicknesses_out = thicknesses_out.view(batch_size, num_samples, max_steps)
        thicknesses_state_out = thicknesses_state_out.view(
            batch_size, num_samples, max_steps
        )
        log_prob_mat_out = log_prob_mat_out.view(batch_size, num_samples, max_steps)
        log_prob_thick_out = log_prob_thick_out.view(batch_size, num_samples, max_steps)
        log_prob_thick_state_out = log_prob_thick_state_out.view(
            batch_size, num_samples, max_steps
        )
        entropy_out = entropy_out.view(batch_size, num_samples, max_steps)
        entropy_state_out = entropy_state_out.view(batch_size, num_samples, max_steps)
        is_valid_out = is_valid_out.float().view(batch_size, num_samples, max_steps)

        return InverseDesignerDecodeOutput(
            materials=materials_out,
            thicknesses=thicknesses_out,
            thicknesses_state=thicknesses_state_out,
            log_prob_mat=log_prob_mat_out,
            log_prob_thick=log_prob_thick_out,
            log_prob_thick_state=log_prob_thick_state_out,
            entropy=entropy_out,
            entropy_state=entropy_state_out,
            is_valid=is_valid_out,
            batch_size=[batch_size, num_samples, max_steps],
        )

    def _compute_sequence_validity_mask(
        self, materials: Tensor, eos_positions: Tensor
    ) -> Tensor:
        predecessor_indices = (eos_positions - 1).clamp(min=0)
        batch_indices = torch.arange(materials.shape[0], device=materials.device)
        pred_tokens = materials[batch_indices, predecessor_indices]
        positions = torch.arange(materials.shape[1], device=materials.device)
        interior = (positions > 0) & (positions < predecessor_indices.unsqueeze(1))
        return (
            (eos_positions >= 3)
            & (materials[:, 0] == self.air_material_idx)
            & self.substrate_mask[pred_tokens]
            & (~interior | self.thin_film_mask[materials]).all(dim=1)
        )

    def _compute_thickness_relevance_mask(
        self, materials: Tensor, eos_positions: Tensor
    ) -> Tensor:
        step_positions = torch.arange(
            materials.shape[1], device=materials.device
        ).unsqueeze(0)
        has_eos = eos_positions >= 0
        valid_steps = step_positions <= eos_positions.unsqueeze(1)
        valid_steps = valid_steps & has_eos.unsqueeze(1)
        next_materials = torch.full_like(materials, self.padding_token_idx)
        next_materials[:, :-1] = materials[:, 1:]
        thick_relevant = valid_steps
        thick_relevant &= step_positions > 0
        thick_relevant &= materials != self.padding_token_idx
        thick_relevant &= materials != self.start_of_structure_token_idx
        thick_relevant &= materials != self.end_of_structure_idx
        thick_relevant &= next_materials != self.end_of_structure_idx
        return thick_relevant

    def _build_thickness_token_mask(
        self,
        step_idx: int,
        shape: torch.Size,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        mask = torch.ones(shape, dtype=dtype, device=device)
        mask[:, self.start_of_structure_token_idx] = 0.0
        mask[:, self.end_of_structure_idx] = 0.0
        mask[:, self.padding_token_idx] = 0.0
        if step_idx == 0:
            mask = torch.zeros_like(mask)
        return mask

    def _compute_expected_thickness_entropy(
        self,
        thickness_mu_all: Tensor,
        thickness_kappa_all: Tensor,
        probs: Tensor,
        thickness_token_mask: Tensor,
    ) -> Tensor:
        alpha = thickness_mu_all * thickness_kappa_all
        beta = (1.0 - thickness_mu_all) * thickness_kappa_all
        beta_entropy = self._compute_beta_entropy(alpha, beta)
        return torch.sum(probs * beta_entropy * thickness_token_mask, dim=-1)

    @staticmethod
    def _compute_material_distribution_stats(
        logits: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        log_probs = torch_functional.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        entropy = -torch.sum(
            torch.where(probs > 0, probs * log_probs, torch.zeros_like(log_probs)),
            dim=-1,
        )
        return log_probs, probs, entropy

    @staticmethod
    def _sample_material_indices(logits: Tensor, greedy: bool) -> Tensor:
        if greedy:
            return torch.argmax(logits, dim=-1)
        return torch.distributions.Categorical(logits=logits).sample()

    def _sample_thickness_values(
        self, thickness_mu: Tensor, thickness_kappa: Tensor, greedy: bool
    ) -> Tuple[Tensor, Tensor]:
        alpha = thickness_mu * thickness_kappa
        beta = (1.0 - thickness_mu) * thickness_kappa
        if greedy:
            normalized_thickness = thickness_mu
        else:
            normalized_thickness = torch.distributions.Beta(alpha, beta).sample()
        normalized_thickness = torch.clamp(
            normalized_thickness,
            min=self.normalized_thickness_epsilon,
            max=1.0 - self.normalized_thickness_epsilon,
        )
        thickness = self.t_min_um + normalized_thickness * (
            self.t_max_um - self.t_min_um
        )
        log_prob = self._compute_beta_log_prob_physical(thickness, alpha, beta)
        return thickness, log_prob

    def _create_padding_mask(self, materials: Tensor) -> Tensor:
        input_padding_arr = torch.where(
            materials == self.padding_token_idx, -torch.inf, 0
        )
        mask = input_padding_arr.unsqueeze(1).expand(-1, input_padding_arr.size(1), -1)
        return einops.repeat(
            mask,
            "batch pos_from pos_to -> batch num_heads pos_from pos_to",
            num_heads=self.decoder_num_heads,
        )

    _cache_compatible_padding_mask = _create_padding_mask

    def _encode_rta_context_pre(self, rta_targets: Tensor) -> Tensor:
        if rta_targets.ndim != 3 or rta_targets.shape[-1] != 3:
            raise ValueError(f"Invalid RTA shape: {rta_targets.shape}")
        rta_targets_with_pos = self.rta_positional_encoder(rta_targets)
        return self.rta_encoder(rta_targets_with_pos)

    def _encode_rta_context(self, rta_targets: Tensor) -> Tensor:
        context = self._encode_rta_context_pre(rta_targets)
        if len(self.rta_encoder_blocks) == 0:
            return context
        encoder_mask = self._create_rta_encoder_attention_mask(context)
        for encoder_block in self.rta_encoder_blocks:
            context = encoder_block(context, padding_mask=encoder_mask)
        return context

    def _create_rta_encoder_attention_mask(self, context: Tensor) -> Tensor:
        if self.encoder_num_heads is None:
            raise ValueError("encoder_num_heads must be set when encoder is enabled.")
        batch_size, num_wavelengths, _embedding_size = context.shape
        return torch.zeros(
            (batch_size, self.encoder_num_heads, num_wavelengths, num_wavelengths),
            device=context.device,
            dtype=context.dtype,
        )

    def _normalize_rta_targets(self, rta_targets: Tensor) -> Tensor:
        if rta_targets.ndim == 2:
            batch_size, num_points = rta_targets.shape
            if num_points % 3 != 0:
                raise ValueError(f"Invalid RTA shape: {rta_targets.shape}")
            rta_targets = rta_targets.reshape((batch_size, num_points // 3, 3))
        if rta_targets.ndim == 3:
            if rta_targets.shape[-1] != 3:
                raise ValueError(f"Invalid RTA shape: {rta_targets.shape}")
            return (rta_targets - self.rta_mean) / (
                self.rta_std + self.normalization_epsilon
            )
        raise ValueError(f"Invalid RTA shape: {rta_targets.shape}")

    def _normalize_thicknesses(self, thicknesses: Tensor) -> Tensor:
        dtype = torch.promote_types(thicknesses.dtype, torch.float32)
        minimum = self.t_min_um.to(dtype)
        span = self.t_max_um.to(dtype) - minimum
        return ((thicknesses.to(dtype) - minimum) / span).clamp(0.0, 1.0)

    def _map_thickness_head_outputs(
        self, thickness_raw: Tensor
    ) -> Tuple[Tensor, Tensor]:
        mean_raw = thickness_raw[..., 0]
        kappa_raw = thickness_raw[..., 1]
        thickness_mu = torch.sigmoid(mean_raw)
        thickness_mu = torch.clamp(
            thickness_mu,
            min=self.mu_minimum_epsilon,
            max=1.0 - self.mu_minimum_epsilon,
        )
        thickness_kappa = torch.nn.functional.softplus(kappa_raw) + self.kappa_floor
        thickness_kappa = torch.clamp(
            thickness_kappa, min=self.kappa_floor, max=self.kappa_maximum
        )
        return thickness_mu, thickness_kappa

    def _compute_beta_log_prob(
        self, normalized_thickness: Tensor, alpha: Tensor, beta: Tensor
    ) -> Tensor:
        normalized_thickness = torch.clamp(
            normalized_thickness,
            min=self.normalized_thickness_epsilon,
            max=1.0 - self.normalized_thickness_epsilon,
        )
        log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        return (
            (alpha - 1.0) * torch.log(normalized_thickness)
            + (beta - 1.0) * torch.log1p(-normalized_thickness)
            - log_beta
        )

    def _compute_beta_log_prob_physical(
        self, thickness: Tensor, alpha: Tensor, beta: Tensor
    ) -> Tensor:
        thickness_range = self.t_max_um - self.t_min_um
        normalized_thickness = (thickness - self.t_min_um) / thickness_range
        log_prob = self._compute_beta_log_prob(
            normalized_thickness=normalized_thickness,
            alpha=alpha,
            beta=beta,
        )
        return log_prob - torch.log(thickness_range)

    def _compute_beta_entropy(self, alpha: Tensor, beta: Tensor) -> Tensor:
        log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        return (
            log_beta
            - (alpha - 1.0) * torch.digamma(alpha)
            - (beta - 1.0) * torch.digamma(beta)
            + (alpha + beta - 2.0) * torch.digamma(alpha + beta)
        )

    @staticmethod
    def _gather_params(params: Tensor, idx: Tensor) -> Tensor:
        """
        Gathers the parameters corresponding to the given indices. Can be used to gather thicknesses params
        corresponding to the selected material.
        """
        return params.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
