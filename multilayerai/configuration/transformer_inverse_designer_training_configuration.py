from dataclasses import dataclass
from typing import Any, List, Literal, Mapping, Optional, Self, Tuple

from multilayerai.activation import DEFAULT_ACTIVATION
from multilayerai.configuration.material_roles import resolve_material_aliases
from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    DEFAULT_NUM_THICKNESS_FREQUENCIES,
    PositionEmbeddingType,
    TransformerNormStyle,
    periodic_feature_count,
    resolve_transformer_norm_style,
    validate_kv_cache,
    validate_num_thickness_frequencies,
    validate_position_embedding_type,
)


def validate_transformer_inverse_designer_encoder_decoder_configuration(
    config: "TransformerInverseDesignerTrainingConfiguration",
) -> None:
    if config.embedding_size % config.decoder_num_heads != 0:
        raise ValueError("embedding_size must be divisible by decoder_num_heads.")

    num_encoder_blocks = config.num_encoder_blocks or 0
    if num_encoder_blocks < 0:
        raise ValueError("num_encoder_blocks must be >= 0.")
    if num_encoder_blocks > 0:
        if config.encoder_num_heads is None or config.encoder_num_heads <= 0:
            raise ValueError("encoder_num_heads must be > 0 when encoder is enabled.")
        if config.encoder_ff_hidden_dim is None or config.encoder_ff_hidden_dim <= 0:
            raise ValueError(
                "encoder_ff_hidden_dim must be > 0 when encoder is enabled."
            )
        if config.embedding_size % config.encoder_num_heads != 0:
            raise ValueError(
                "embedding_size must be divisible by encoder_num_heads when encoder is enabled."
            )


@dataclass
class TransformerInverseDesignerTrainingConfiguration:
    dataset_path: Optional[str]
    refractive_indices_dir: Optional[str]
    output_path: Optional[str]

    seed: int = 0
    cache_data: bool = False
    train_batch_size: int = 64
    eval_batch_size: int = 128
    num_epochs: int = 50
    num_workers: int = 0

    model_type: Literal["transformer"] = "transformer"
    embedding_size: int = 128
    decoder_ff_hidden_dim: int = 512
    decoder_num_heads: int = 4
    num_decoder_blocks: int = 4
    max_seq_len: int = 32
    activation: str = DEFAULT_ACTIVATION
    use_layer_norm: bool = True
    transformer_norm_style: Optional[TransformerNormStyle] = None
    is_fanformer: bool = False
    fan_p_ratio: float = DEFAULT_FAN_P_RATIO

    num_encoder_blocks: Optional[int] = 0
    encoder_num_heads: Optional[int] = None
    encoder_ff_hidden_dim: Optional[int] = None

    t_min_um: float = 0.01
    t_max_um: float = 0.50
    num_thickness_frequencies: int = DEFAULT_NUM_THICKNESS_FREQUENCIES

    training_method: Literal["sft", "ppo", "grpo", "dpo"] = "sft"

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    invalid_penalty: float = -1.0
    unfinished_penalty: float = -1.0

    reward_mode: Literal["l1", "shape_aware", "band_contrast"] = "l1"
    reward_shape_weight: float = 0.5
    reward_l1_weight: float = 1.0
    reward_band_weight: float = 0.5
    max_eval_batches: Optional[int] = None

    tmm_backend: Literal["vectorized", "differentiable"] = "vectorized"

    sft_thickness_loss_weight: float = 1.0

    ppo_clip_eps: float = 0.2
    ppo_gamma: float = 0.99
    ppo_lambda: float = 0.95
    ppo_epochs_per_iter: int = 4
    grpo_epochs_per_iter: int = 4
    ppo_entropy_coef: float = 0.01
    ppo_value_coef: float = 0.5
    ppo_target_kl: float = 0.05

    grpo_group_size: int = 8
    grpo_beta: float = 0.1

    dpo_beta: float = 0.1
    dpo_num_candidates: int = 8
    dpo_epochs_per_iter: int = 4

    load_checkpoint_dir: Optional[str] = None
    resume_checkpoint_dir: Optional[str] = None
    checkpoint_interval_epochs: float = 1.0
    evaluate_test_on_finish: bool = True
    position_embedding_type: PositionEmbeddingType = "rope"
    thin_film_materials: Optional[List[str]] = None
    substrate_materials: Optional[List[str]] = None
    kv_cache: bool = True

    def resolve_material_role_indices(
        self, materials_to_indices: Mapping[str, int]
    ) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        def indices_for(
            aliases: Optional[List[str]], field: str
        ) -> Optional[List[int]]:
            if aliases is None:
                return None
            selected = resolve_material_aliases(
                aliases, materials_to_indices, field=field
            )
            return [materials_to_indices[alias] for alias in selected]

        return (
            indices_for(self.thin_film_materials, "thin_film_materials"),
            indices_for(self.substrate_materials, "substrate_materials"),
        )

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> Self:
        """Read a run configuration, including those saved by older trainers."""
        retired_fields = {"log_to_wandb", "wandb_project", "wandb_run_id"}
        return cls(**{k: v for k, v in settings.items() if k not in retired_fields})

    def __post_init__(self) -> None:
        validate_kv_cache(self.kv_cache)
        validate_position_embedding_type(self.position_embedding_type)
        validate_num_thickness_frequencies(self.num_thickness_frequencies)
        if not isinstance(self.evaluate_test_on_finish, bool):
            raise ValueError("evaluate_test_on_finish must be a boolean.")
        if self.seed < 0:
            raise ValueError("seed must be >= 0.")
        if self.train_batch_size <= 0:
            raise ValueError("train_batch_size must be > 0.")
        if self.eval_batch_size <= 0:
            raise ValueError("eval_batch_size must be > 0.")
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be > 0.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be > 0.")
        if self.embedding_size <= 0:
            raise ValueError("embedding_size must be > 0.")
        if self.decoder_ff_hidden_dim <= 0:
            raise ValueError("decoder_ff_hidden_dim must be > 0.")
        if self.decoder_num_heads <= 0:
            raise ValueError("decoder_num_heads must be > 0.")
        if self.num_decoder_blocks <= 0:
            raise ValueError("num_decoder_blocks must be > 0.")
        if self.t_min_um <= 0:
            raise ValueError("t_min_um must be > 0.")
        if self.t_max_um <= self.t_min_um:
            raise ValueError("t_max_um must be > t_min_um.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0.")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0.")
        if self.checkpoint_interval_epochs <= 0:
            raise ValueError("checkpoint_interval_epochs must be > 0.")
        if self.sft_thickness_loss_weight < 0:
            raise ValueError("sft_thickness_loss_weight must be >= 0.")
        if self.reward_mode not in {"l1", "shape_aware", "band_contrast"}:
            raise ValueError(
                "reward_mode must be 'l1', 'shape_aware', or 'band_contrast'."
            )
        if self.reward_shape_weight < 0:
            raise ValueError("reward_shape_weight must be >= 0.")
        if self.reward_l1_weight < 0:
            raise ValueError("reward_l1_weight must be >= 0.")
        if self.reward_band_weight < 0:
            raise ValueError("reward_band_weight must be >= 0.")
        if self.max_eval_batches is not None and self.max_eval_batches <= 0:
            raise ValueError("max_eval_batches must be > 0 when provided.")
        if self.tmm_backend not in {"vectorized", "differentiable"}:
            raise ValueError("tmm_backend must be 'vectorized' or 'differentiable'.")
        resume_checkpoint_dir = self.resume_checkpoint_dir
        if isinstance(resume_checkpoint_dir, str) and len(resume_checkpoint_dir) == 0:
            resume_checkpoint_dir = None
        load_checkpoint_dir = self.load_checkpoint_dir
        if isinstance(load_checkpoint_dir, str) and len(load_checkpoint_dir) == 0:
            load_checkpoint_dir = None
        if resume_checkpoint_dir is not None and load_checkpoint_dir is not None:
            raise ValueError(
                "resume_checkpoint_dir and load_checkpoint_dir are mutually exclusive."
            )
        self.transformer_norm_style = resolve_transformer_norm_style(
            self.transformer_norm_style, self.is_fanformer, self.use_layer_norm
        )
        if self.is_fanformer:
            periodic_feature_count(self.embedding_size, self.fan_p_ratio)

    def validate(self) -> None:
        validate_kv_cache(self.kv_cache)
        validate_transformer_inverse_designer_encoder_decoder_configuration(self)

        if self.model_type != "transformer":
            raise ValueError(f"Unsupported model_type: {self.model_type}")
        if self.training_method not in {"sft", "ppo", "grpo", "dpo"}:
            raise ValueError(f"Unknown training_method: {self.training_method}")
        resume_checkpoint_dir = self.resume_checkpoint_dir
        if isinstance(resume_checkpoint_dir, str) and len(resume_checkpoint_dir) == 0:
            resume_checkpoint_dir = None
        load_checkpoint_dir = self.load_checkpoint_dir
        if isinstance(load_checkpoint_dir, str) and len(load_checkpoint_dir) == 0:
            load_checkpoint_dir = None
        if resume_checkpoint_dir is not None and load_checkpoint_dir is not None:
            raise ValueError(
                "resume_checkpoint_dir and load_checkpoint_dir are mutually exclusive."
            )
        if self.invalid_penalty > 0:
            raise ValueError("invalid_penalty must be <= 0.")
        if self.unfinished_penalty > 0:
            raise ValueError("unfinished_penalty must be <= 0.")

        if self.training_method == "ppo":
            if self.ppo_epochs_per_iter < 1:
                raise ValueError("ppo_epochs_per_iter must be >= 1.")
            if self.ppo_gamma <= 0 or self.ppo_gamma > 1:
                raise ValueError("ppo_gamma must be in (0, 1].")
            if self.ppo_lambda < 0 or self.ppo_lambda > 1:
                raise ValueError("ppo_lambda must be in [0, 1].")
            if self.ppo_clip_eps <= 0:
                raise ValueError("ppo_clip_eps must be > 0.")
            if self.ppo_entropy_coef < 0:
                raise ValueError("ppo_entropy_coef must be >= 0.")
            if self.ppo_value_coef < 0:
                raise ValueError("ppo_value_coef must be >= 0.")
            if self.ppo_target_kl <= 0:
                raise ValueError("ppo_target_kl must be > 0.")

        if self.training_method == "grpo":
            if self.grpo_group_size < 2:
                raise ValueError("grpo_group_size must be >= 2.")
            if self.grpo_beta <= 0:
                raise ValueError("grpo_beta must be > 0.")
            if self.grpo_epochs_per_iter < 1:
                raise ValueError("grpo_epochs_per_iter must be >= 1.")

        if self.training_method == "dpo":
            if self.dpo_beta <= 0:
                raise ValueError("dpo_beta must be > 0.")
            if self.dpo_num_candidates < 2:
                raise ValueError("dpo_num_candidates must be >= 2.")
            if self.dpo_epochs_per_iter < 1:
                raise ValueError("dpo_epochs_per_iter must be >= 1.")
