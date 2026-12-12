from dataclasses import dataclass
from math import inf
from typing import Any, Collection, Mapping, Optional, Self, Union

from multilayerai.activation import DEFAULT_ACTIVATION
from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    PositionEmbeddingType,
    TransformerNormStyle,
    periodic_feature_count,
    resolve_transformer_norm_style,
    validate_position_embedding_type,
)


@dataclass
class TransformerRTAPredictorTrainingConfiguration:
    dataset_path: str
    output_path: str
    embedding_size: int = 128
    ff_hidden_dim: int = 4 * embedding_size
    num_heads: int = 4
    num_encoder_blocks: Union[int, Collection[int]] = (0, 1, 2, 3, 4)
    num_epochs: int = 64
    batch_size: int = 128
    validation_batch_size: int = 1024
    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    early_stopping_epochs_threshold: int = 3
    activation: str = DEFAULT_ACTIVATION
    use_layer_norm: bool = True
    transformer_norm_style: Optional[TransformerNormStyle] = None
    is_fanformer: bool = False
    fan_p_ratio: float = DEFAULT_FAN_P_RATIO
    cache_data: bool = False
    resume_checkpoint_dir: Optional[str] = None
    evaluate_test_on_finish: bool = True
    position_embedding_type: PositionEmbeddingType = "rope"
    early_stopping_min_delta: float = 0.0

    @classmethod
    def from_saved_dict(cls, settings: Mapping[str, Any]) -> Self:
        return cls(**{"activation": "relu", **settings})

    def __post_init__(self) -> None:
        validate_position_embedding_type(self.position_embedding_type)
        if not isinstance(self.evaluate_test_on_finish, bool):
            raise ValueError("evaluate_test_on_finish must be a boolean.")
        delta = self.early_stopping_min_delta
        if type(delta) not in (int, float) or not 0 <= delta < inf:
            raise ValueError("early_stopping_min_delta must be finite and nonnegative.")
        self.transformer_norm_style = resolve_transformer_norm_style(
            self.transformer_norm_style, self.is_fanformer, self.use_layer_norm
        )
        if self.is_fanformer:
            periodic_feature_count(self.embedding_size, self.fan_p_ratio)
