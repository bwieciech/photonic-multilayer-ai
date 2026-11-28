import json
import unittest
from dataclasses import asdict
from typing import get_args, get_type_hints

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)


class TestPositionEmbeddingConfiguration(unittest.TestCase):
    def test_both_models_default_to_rope_and_round_trip_all_explicit_types(
        self,
    ) -> None:
        # given
        for config_type, read_saved, extra in (
            (
                TransformerRTAPredictorTrainingConfiguration,
                TransformerRTAPredictorTrainingConfiguration.from_saved_dict,
                {},
            ),
            (
                TransformerInverseDesignerTrainingConfiguration,
                TransformerInverseDesignerTrainingConfiguration.from_dict,
                {"refractive_indices_dir": "indices"},
            ),
        ):
            settings = {"dataset_path": "data.hdf5", "output_path": "runs", **extra}
            with self.subTest(config_type=config_type):
                # when / then
                self.assertEqual(
                    set(
                        get_args(get_type_hints(config_type)["position_embedding_type"])
                    ),
                    {"rope", "learned_absolute", "sinusoidal"},
                )
                self.assertEqual(
                    config_type(**settings).position_embedding_type, "rope"
                )
                for mode in ("rope", "learned_absolute", "sinusoidal"):
                    configuration = config_type(
                        **settings, position_embedding_type=mode
                    )
                    saved = json.loads(json.dumps(asdict(configuration)))
                    self.assertEqual(saved["position_embedding_type"], mode)
                    self.assertEqual(read_saved(saved).position_embedding_type, mode)

    def test_each_model_rejects_unknown_and_null_encodings(self) -> None:
        # given
        for config_type, extra in (
            (TransformerRTAPredictorTrainingConfiguration, {}),
            (
                TransformerInverseDesignerTrainingConfiguration,
                {"refractive_indices_dir": "indices"},
            ),
        ):
            for invalid in ("unknown", None):
                # when / then
                with (
                    self.subTest(config_type=config_type, invalid=invalid),
                    self.assertRaisesRegex(ValueError, "position_embedding_type"),
                ):
                    config_type(
                        dataset_path="data.hdf5",
                        output_path="runs",
                        position_embedding_type=invalid,
                        **extra,
                    )
