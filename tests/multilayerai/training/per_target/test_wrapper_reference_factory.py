import unittest
from unittest.mock import MagicMock, patch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.scripts.train_transformer_inverse_designer import build_wrapper


class TestWrapperReferenceFactory(unittest.TestCase):
    def test_group_methods_deepcopy_and_evaluate_missing_reference_model(self) -> None:
        # given
        model = MagicMock()
        dataset = MagicMock()
        optimizer = MagicMock()
        refractive_indices_by_alias = {"Air": lambda wavelength_um: 1.00027}
        wrapper_paths = {
            "dpo": (
                "multilayerai.scripts.train_transformer_inverse_designer."
                "DPOInverseDesignerTrainingWrapper"
            ),
            "grpo": (
                "multilayerai.scripts.train_transformer_inverse_designer."
                "GRPOInverseDesignerTrainingWrapper"
            ),
        }

        # when / then
        for method, wrapper_path in wrapper_paths.items():
            with self.subTest(method=method):
                configuration = TransformerInverseDesignerTrainingConfiguration(
                    dataset_path="dataset",
                    refractive_indices_dir="refractive-indices",
                    output_path="output",
                    training_method=method,
                )
                copied_reference_model = MagicMock()
                evaluated_reference_model = MagicMock()
                copied_reference_model.eval.return_value = evaluated_reference_model
                wrapper = MagicMock()
                with (
                    patch(
                        "multilayerai.scripts.train_transformer_inverse_designer."
                        "torch.optim.Adam",
                        return_value=optimizer,
                    ),
                    patch(
                        "multilayerai.scripts.train_transformer_inverse_designer."
                        "copy.deepcopy",
                        return_value=copied_reference_model,
                    ) as deepcopy_mock,
                    patch(wrapper_path, return_value=wrapper) as wrapper_class_mock,
                ):
                    result = build_wrapper(
                        config=configuration,
                        model=model,
                        train_dataset=dataset,
                        refractive_indices_by_alias=refractive_indices_by_alias,
                    )

                deepcopy_mock.assert_called_once_with(model)
                copied_reference_model.eval.assert_called_once_with()
                self.assertIs(
                    wrapper_class_mock.call_args.kwargs["reference_model"],
                    evaluated_reference_model,
                )
                self.assertIs(
                    wrapper_class_mock.call_args.kwargs["optimizer"], optimizer
                )
                self.assertIs(result, wrapper)


if __name__ == "__main__":
    unittest.main()
