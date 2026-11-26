import unittest
from dataclasses import asdict

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)


class TestFANFormerConfiguration(unittest.TestCase):
    def test_architecture_defaults_and_custom_ratio_round_trip_for_both_trainers(
        self,
    ) -> None:
        # given
        configurations = (
            (TransformerRTAPredictorTrainingConfiguration, {}),
            (
                TransformerInverseDesignerTrainingConfiguration,
                {"refractive_indices_dir": "indices"},
            ),
        )
        for config_type, extra in configurations:
            settings = dict(dataset_path="dataset.hdf5", output_path="runs", **extra)
            with self.subTest(model=config_type.__name__):
                # when
                baseline = config_type(**settings)
                fanformer = config_type(**settings, is_fanformer=True)
                custom = config_type(**settings, is_fanformer=True, fan_p_ratio=0.375)

                # then
                self.assertIs(baseline.is_fanformer, False)
                self.assertEqual(baseline.transformer_norm_style, "post")
                self.assertEqual(fanformer.transformer_norm_style, "pre")
                self.assertTrue(fanformer.use_layer_norm)
                self.assertEqual(fanformer.fan_p_ratio, 0.25)
                self.assertEqual(custom, config_type(**asdict(custom)))
                self.assertEqual(custom.fan_p_ratio, 0.375)
                self.assertIs(asdict(custom)["is_fanformer"], True)

    def test_both_trainers_reject_invalid_ratios_and_incompatible_norm_settings(
        self,
    ) -> None:
        # given
        cases = (
            ({"fan_p_ratio": -0.1}, "fan_p_ratio"),
            ({"fan_p_ratio": 0}, "fan_p_ratio"),
            ({"fan_p_ratio": 0.51}, "fan_p_ratio"),
            ({"fan_p_ratio": float("nan")}, "fan_p_ratio"),
            ({"fan_p_ratio": 0.1}, "at least one periodic feature"),
            ({"transformer_norm_style": "post"}, "requires"),
            ({"use_layer_norm": False}, "requires"),
            ({"is_fanformer": "false"}, "boolean"),
        )
        for config_type, extras in (
            (TransformerRTAPredictorTrainingConfiguration, {}),
            (
                TransformerInverseDesignerTrainingConfiguration,
                {"refractive_indices_dir": "indices"},
            ),
        ):
            for overrides, message in cases:
                settings = dict(
                    dataset_path="dataset.hdf5",
                    output_path="runs",
                    embedding_size=8,
                    is_fanformer=True,
                    **extras,
                )
                settings.update(overrides)

                # when / then
                with (
                    self.subTest(model=config_type.__name__, overrides=overrides),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    config_type(**settings)
