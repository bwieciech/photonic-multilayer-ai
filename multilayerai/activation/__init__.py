from torch import nn

DEFAULT_ACTIVATION = "gelu"
ACTIVATIONS_BY_NAME = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


def get_activation_instance(activation_name: str, **_: object) -> nn.Module:
    if activation_name not in ACTIVATIONS_BY_NAME:
        raise ValueError(
            f"Unknown activation function: {activation_name}, available activations are: {', '.join(ACTIVATIONS_BY_NAME)}"
        )
    return ACTIVATIONS_BY_NAME[activation_name]()
