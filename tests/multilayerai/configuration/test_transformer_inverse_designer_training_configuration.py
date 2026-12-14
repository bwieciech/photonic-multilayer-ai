import unittest
from dataclasses import asdict

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)


class TestTransformerInverseDesignerTrainingConfiguration(unittest.TestCase):
    def test_kv_cache_defaults_to_true_and_is_validated_when_loading_settings(
        self,
    ) -> None:
        # given
        config = TransformerInverseDesignerTrainingConfiguration
        settings = dict(
            dataset_path=None, refractive_indices_dir=None, output_path=None
        )
        # when / then
        self.assertIs(config.from_dict(settings).kv_cache, True)
        for enabled in (False, True):
            loaded = config.from_dict(dict(settings, kv_cache=enabled))
            self.assertIs(asdict(loaded)["kv_cache"], enabled)
        for invalid in ("true", "false", "static", "full", "off", None, 1, 0, [], {}):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "kv_cache"),
            ):
                config.from_dict(dict(settings, kv_cache=invalid))

    def test_explicit_validation_checks_modified_settings(self) -> None:
        # given
        config = TransformerInverseDesignerTrainingConfiguration(None, None, None)
        # when / then
        config.kv_cache = "false"
        with self.assertRaisesRegex(ValueError, "kv_cache"):
            config.validate()
        config.kv_cache = False
        config.resume_checkpoint_dir = "resume"
        config.load_checkpoint_dir = "initialize"
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            config.validate()

    def test_thickness_frequency_count_defaults_to_eight_and_round_trips(self) -> None:
        # given
        settings = dict(
            dataset_path="data.hdf5",
            refractive_indices_dir="indices",
            output_path="runs",
        )
        config_type = TransformerInverseDesignerTrainingConfiguration

        # when / then
        self.assertEqual(config_type.from_dict(settings).num_thickness_frequencies, 8)
        for count in (1, 3, 8, 126):
            with self.subTest(count=count):
                configuration = config_type(**settings, num_thickness_frequencies=count)
                self.assertEqual(
                    config_type.from_dict(
                        asdict(configuration)
                    ).num_thickness_frequencies,
                    count,
                )
        for invalid in (0, -1, 127, 2.5, True, None):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "num_thickness_frequencies"),
            ):
                config_type(**settings, num_thickness_frequencies=invalid)

    def test_test_evaluation_requires_an_explicit_boolean(self) -> None:
        # given
        settings = dict(
            dataset_path="data.hdf5",
            refractive_indices_dir="indices",
            output_path="runs",
        )

        # when / then
        for value in ("false", 0, None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "must be a boolean"),
            ):
                TransformerInverseDesignerTrainingConfiguration.from_dict(
                    dict(settings, evaluate_test_on_finish=value)
                )

    def test_activation_defaults_to_gelu_and_accepts_explicit_settings(
        self,
    ) -> None:
        # given
        settings = dict(
            dataset_path="data.hdf5",
            refractive_indices_dir="indices",
            output_path="runs",
        )
        config = TransformerInverseDesignerTrainingConfiguration

        # when / then
        self.assertEqual(config.from_dict(settings).activation, "gelu")
        for name in ("gelu", "relu", "sigmoid", "tanh"):
            with self.subTest(activation=name):
                explicit = dict(settings, activation=name)
                self.assertEqual(config.from_dict(explicit).activation, name)

    def test_saved_config_ignores_retired_logging_fields_and_rejects_typos(
        self,
    ) -> None:
        settings = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "indices",
            "output_path": "runs",
        }
        legacy = dict(
            settings, log_to_wandb=True, wandb_project="project", wandb_run_id="old-run"
        )
        parsed = TransformerInverseDesignerTrainingConfiguration.from_dict(legacy)
        expected = TransformerInverseDesignerTrainingConfiguration(**settings)
        self.assertEqual(asdict(parsed), asdict(expected))
        with self.assertRaisesRegex(TypeError, "num_epohs"):
            TransformerInverseDesignerTrainingConfiguration.from_dict(
                dict(legacy, num_epohs=10)
            )

    def test_post_init_rejects_invalid_configuration_values(self) -> None:
        # given
        valid_kwargs = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "refractive_indices",
            "output_path": "output",
            "cache_data": False,
            "train_batch_size": 1,
            "eval_batch_size": 1,
            "num_epochs": 1,
            "num_workers": 0,
            "model_type": "transformer",
            "embedding_size": 1,
            "decoder_ff_hidden_dim": 1,
            "decoder_num_heads": 1,
            "num_decoder_blocks": 1,
            "max_seq_len": 1,
            "activation": "relu",
            "use_layer_norm": True,
            "is_fanformer": False,
            "t_min_um": 0.01,
            "t_max_um": 0.02,
            "training_method": "sft",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "invalid_penalty": -1.0,
            "unfinished_penalty": -1.0,
            "sft_thickness_loss_weight": 1.0,
            "checkpoint_interval_epochs": 1.0,
        }

        # when / then
        cases = [
            ("seed", -1),
            ("train_batch_size", 0),
            ("eval_batch_size", 0),
            ("num_epochs", 0),
            ("num_workers", -1),
            ("max_seq_len", 0),
            ("embedding_size", 0),
            ("decoder_ff_hidden_dim", 0),
            ("decoder_num_heads", 0),
            ("num_decoder_blocks", 0),
            ("t_min_um", 0.0),
            ("t_max_um", valid_kwargs["t_min_um"]),
            ("learning_rate", 0.0),
            ("weight_decay", -0.1),
            ("max_grad_norm", 0.0),
            ("checkpoint_interval_epochs", 0.0),
            ("sft_thickness_loss_weight", -0.1),
            ("reward_mode", "unknown"),
            ("reward_shape_weight", -0.1),
            ("reward_l1_weight", -0.1),
            ("reward_band_weight", -0.1),
            ("transformer_norm_style", "unknown"),
            ("tmm_backend", "unsupported"),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                kwargs = dict(valid_kwargs)
                kwargs[key] = value
                with self.assertRaises(ValueError):
                    _ = TransformerInverseDesignerTrainingConfiguration(**kwargs)

        kwargs = dict(valid_kwargs)
        kwargs["resume_checkpoint_dir"] = "resume-dir"
        kwargs["load_checkpoint_dir"] = "load-dir"
        with self.assertRaises(ValueError):
            _ = TransformerInverseDesignerTrainingConfiguration(**kwargs)

        kwargs = dict(valid_kwargs)
        kwargs["is_fanformer"] = True
        kwargs["fan_p_ratio"] = None
        with self.assertRaises(ValueError):
            _ = TransformerInverseDesignerTrainingConfiguration(**kwargs)

    def test_training_can_disable_individual_loss_terms_and_evaluate_a_single_batch(
        self,
    ) -> None:
        # given
        settings = dict(
            dataset_path="data",
            refractive_indices_dir="indices",
            output_path="runs",
            sft_thickness_loss_weight=0,
            reward_shape_weight=0,
            reward_l1_weight=0,
            reward_band_weight=0,
        )

        # when
        config = TransformerInverseDesignerTrainingConfiguration(
            **settings, max_eval_batches=1
        )
        config.validate()

        # then
        self.assertEqual(config.max_eval_batches, 1)
        with self.assertRaisesRegex(ValueError, "max_eval_batches"):
            TransformerInverseDesignerTrainingConfiguration(
                **settings, max_eval_batches=0
            )

    def test_validate_rejects_invalid_configuration_values(self) -> None:
        # given
        valid_kwargs = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "refractive_indices",
            "output_path": "output",
            "cache_data": False,
            "train_batch_size": 1,
            "eval_batch_size": 1,
            "num_epochs": 1,
            "num_workers": 0,
            "model_type": "transformer",
            "embedding_size": 1,
            "decoder_ff_hidden_dim": 1,
            "decoder_num_heads": 1,
            "num_decoder_blocks": 1,
            "max_seq_len": 1,
            "activation": "relu",
            "use_layer_norm": True,
            "is_fanformer": False,
            "t_min_um": 0.01,
            "t_max_um": 0.02,
            "training_method": "sft",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "invalid_penalty": -1.0,
            "unfinished_penalty": -1.0,
            "sft_thickness_loss_weight": 1.0,
            "checkpoint_interval_epochs": 1.0,
        }

        cases = [
            ({"model_type": "unknown"}, "model_type"),
            ({"training_method": "unknown"}, "training_method"),
            ({"invalid_penalty": 0.1}, "invalid_penalty"),
            ({"unfinished_penalty": 0.1}, "unfinished_penalty"),
            (
                {"embedding_size": 3, "decoder_num_heads": 2},
                "decoder_num_heads_divisibility",
            ),
            ({"num_encoder_blocks": -1}, "num_encoder_blocks"),
            (
                {
                    "num_encoder_blocks": 1,
                    "encoder_num_heads": None,
                    "encoder_ff_hidden_dim": 1,
                },
                "encoder_num_heads",
            ),
            (
                {
                    "num_encoder_blocks": 1,
                    "encoder_num_heads": 1,
                    "encoder_ff_hidden_dim": None,
                },
                "encoder_ff_hidden_dim",
            ),
            (
                {
                    "num_encoder_blocks": 1,
                    "embedding_size": 3,
                    "encoder_num_heads": 2,
                    "encoder_ff_hidden_dim": 1,
                },
                "encoder_num_heads_divisibility",
            ),
            (
                {"training_method": "ppo", "ppo_epochs_per_iter": 0},
                "ppo_epochs_per_iter",
            ),
            ({"training_method": "ppo", "ppo_gamma": 0.0}, "ppo_gamma"),
            ({"training_method": "ppo", "ppo_gamma": 1.1}, "ppo_gamma"),
            ({"training_method": "ppo", "ppo_lambda": -0.1}, "ppo_lambda"),
            ({"training_method": "ppo", "ppo_lambda": 1.1}, "ppo_lambda"),
            ({"training_method": "ppo", "ppo_clip_eps": 0.0}, "ppo_clip_eps"),
            ({"training_method": "ppo", "ppo_entropy_coef": -0.1}, "ppo_entropy_coef"),
            ({"training_method": "ppo", "ppo_value_coef": -0.1}, "ppo_value_coef"),
            ({"training_method": "ppo", "ppo_target_kl": 0.0}, "ppo_target_kl"),
            ({"training_method": "grpo", "grpo_group_size": 1}, "grpo_group_size"),
            ({"training_method": "grpo", "grpo_beta": 0.0}, "grpo_beta"),
            (
                {"training_method": "grpo", "grpo_epochs_per_iter": 0},
                "grpo_epochs_per_iter",
            ),
            ({"training_method": "dpo", "dpo_beta": 0.0}, "dpo_beta"),
            ({"training_method": "dpo", "dpo_num_candidates": 1}, "dpo_num_candidates"),
            (
                {"training_method": "dpo", "dpo_epochs_per_iter": 0},
                "dpo_epochs_per_iter",
            ),
        ]
        for overrides, override_key in cases:
            with self.subTest(override_key=override_key, overrides=overrides):
                kwargs = dict(valid_kwargs)
                kwargs.update(overrides)
                config = TransformerInverseDesignerTrainingConfiguration(**kwargs)

                # when / then
                with self.assertRaises(ValueError):
                    config.validate()

    def test_validate_treats_empty_checkpoint_dirs_as_absent(self) -> None:
        # given
        config_with_empty_resume_dir = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            model_type="transformer",
            embedding_size=1,
            decoder_ff_hidden_dim=1,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=1,
            activation="relu",
            use_layer_norm=True,
            is_fanformer=False,
            t_min_um=0.01,
            t_max_um=0.02,
            training_method="sft",
            learning_rate=1e-4,
            weight_decay=0.0,
            max_grad_norm=1.0,
            invalid_penalty=-1.0,
            unfinished_penalty=-1.0,
            sft_thickness_loss_weight=1.0,
            checkpoint_interval_epochs=1.0,
            resume_checkpoint_dir="",
            load_checkpoint_dir="load_dir",
        )
        config_with_empty_load_dir = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            model_type="transformer",
            embedding_size=1,
            decoder_ff_hidden_dim=1,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=1,
            activation="relu",
            use_layer_norm=True,
            is_fanformer=False,
            t_min_um=0.01,
            t_max_um=0.02,
            training_method="sft",
            learning_rate=1e-4,
            weight_decay=0.0,
            max_grad_norm=1.0,
            invalid_penalty=-1.0,
            unfinished_penalty=-1.0,
            sft_thickness_loss_weight=1.0,
            checkpoint_interval_epochs=1.0,
            resume_checkpoint_dir="resume_dir",
            load_checkpoint_dir="",
        )

        # when / then
        config_with_empty_resume_dir.validate()
        config_with_empty_load_dir.validate()

    def test_post_init_accepts_differentiable_tmm_backend(self) -> None:
        # given
        kwargs = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "refractive_indices",
            "output_path": "output",
            "train_batch_size": 1,
            "eval_batch_size": 1,
            "num_epochs": 1,
            "num_workers": 0,
            "model_type": "transformer",
            "embedding_size": 1,
            "decoder_ff_hidden_dim": 1,
            "decoder_num_heads": 1,
            "num_decoder_blocks": 1,
            "max_seq_len": 1,
            "activation": "relu",
            "use_layer_norm": True,
            "is_fanformer": False,
            "t_min_um": 0.01,
            "t_max_um": 0.02,
            "training_method": "sft",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "invalid_penalty": -1.0,
            "unfinished_penalty": -1.0,
            "sft_thickness_loss_weight": 1.0,
            "checkpoint_interval_epochs": 1.0,
            "tmm_backend": "differentiable",
        }

        # when
        config = TransformerInverseDesignerTrainingConfiguration(**kwargs)

        # then
        self.assertEqual(config.tmm_backend, "differentiable")


if __name__ == "__main__":
    unittest.main()
