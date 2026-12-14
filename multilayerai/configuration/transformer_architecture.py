from typing import Literal, Optional


TransformerNormStyle = Literal["post", "pre"]
PositionEmbeddingType = Literal["rope", "learned_absolute", "sinusoidal"]
DEFAULT_FAN_P_RATIO = 0.25
DEFAULT_NUM_THICKNESS_FREQUENCIES = 8


def validate_kv_cache(kv_cache: bool) -> None:
    if not isinstance(kv_cache, bool):
        raise ValueError("kv_cache must be a boolean.")


def validate_num_thickness_frequencies(num_thickness_frequencies: int) -> None:
    # The largest angular frequency, 2*pi*2**(K-1), must fit in float32.
    if (
        type(num_thickness_frequencies) is not int
        or not 1 <= num_thickness_frequencies <= 126
    ):
        raise ValueError("num_thickness_frequencies must be an integer from 1 to 126.")


def validate_position_embedding_type(position_embedding_type: str) -> None:
    if position_embedding_type not in ("rope", "learned_absolute", "sinusoidal"):
        raise ValueError(
            "position_embedding_type must be 'rope', 'learned_absolute', or 'sinusoidal'."
        )


def resolve_transformer_norm_style(
    style: Optional[TransformerNormStyle], is_fanformer: bool, use_layer_norm: bool
) -> TransformerNormStyle:
    if not isinstance(is_fanformer, bool):
        raise ValueError("is_fanformer must be a boolean.")
    if style is None:
        style = "pre" if is_fanformer else "post"
    if style not in {"pre", "post"}:
        raise ValueError("transformer_norm_style must be 'post' or 'pre'.")
    if is_fanformer and (style != "pre" or not use_layer_norm):
        raise ValueError(
            "FANFormer requires use_layer_norm=True and transformer_norm_style='pre'."
        )
    return style


def periodic_feature_count(embedding_size: int, fan_p_ratio: float) -> int:
    if not isinstance(fan_p_ratio, (int, float)) or not 0 < fan_p_ratio <= 0.5:
        raise ValueError("fan_p_ratio must be in (0, 0.5].")
    count = int(embedding_size * fan_p_ratio)
    if count < 1:
        raise ValueError("fan_p_ratio must allocate at least one periodic feature.")
    return count
