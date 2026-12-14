import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.checkpoint_evaluation import (
    build_model_from_checkpoint,
    load_run_configuration,
)
from multilayerai.scripts import train_transformer_inverse_designer as training
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class TestInverseTrainingMaterialRoles(unittest.TestCase):
    def test_fresh_policy_and_reloaded_checkpoint_agree_on_constrained_predictions(
        self,
    ) -> None:
        # given
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        path = str(root / "targets.hdf5")
        write_minimal_target_dataset(
            path,
            materials=["Si", "Air", "Ge"],
            train_chunk_rows=[2],
            validation_chunk_rows=[1],
        )
        indices = make_minimal_refractive_index_dir(
            {"Ge": (4.0, 0.1), "Si": (3.4, 0.0)}
        )
        self.addCleanup(indices.cleanup)
        with RTADataset(
            path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            targets = torch.as_tensor(dataset[0].target_rta).unsqueeze(0)
            si, air, ge = (dataset.materials_to_indices[m] for m in ("Si", "Air", "Ge"))
            end = dataset.end_of_structure_idx
            prefix = torch.tensor([[dataset.start_of_structure_idx, air, ge, si]])
            thicknesses = torch.tensor([[0.0, 0.0, 0.2, 0.0]])
            statistics = dataset.compute_normalization_stats()
            for fanformer in (False, True):
                with self.subTest(fanformer=fanformer):
                    config = TransformerInverseDesignerTrainingConfiguration(
                        path,
                        indices.name,
                        str(root),
                        seed=17,
                        num_epochs=1,
                        train_batch_size=2,
                        training_method="ppo",
                        ppo_epochs_per_iter=1,
                        max_seq_len=6,
                        embedding_size=8,
                        decoder_num_heads=2,
                        decoder_ff_hidden_dim=16,
                        num_decoder_blocks=1,
                        num_encoder_blocks=1,
                        encoder_num_heads=2,
                        encoder_ff_hidden_dim=12,
                        activation="tanh",
                        position_embedding_type="learned_absolute",
                        kv_cache=False,
                        num_thickness_frequencies=2,
                        is_fanformer=fanformer,
                        fan_p_ratio=0.375,
                        use_layer_norm=fanformer,
                        transformer_norm_style="pre",
                        thin_film_materials=["Ge"],
                        substrate_materials=["Si"],
                    )

                    # when
                    with patch.object(
                        training, "evaluate_selected_checkpoint"
                    ) as final_evaluation:
                        run = training.train_model(
                            config, "in-memory", logging.getLogger(__name__)
                        )
                    trained = final_evaluation.call_args.args[1].eval()
                    device = next(trained.parameters()).device
                    saved = load_run_configuration(run)
                    restored = build_model_from_checkpoint(
                        saved,
                        dataset,
                        str(Path(run) / training.CHECKPOINT_FILENAME),
                        device,
                    )
                    with torch.no_grad():
                        inputs = (
                            targets.to(device),
                            prefix.to(device),
                            thicknesses.to(device),
                        )
                        before = trained(*inputs)
                        after = restored(*inputs)

                    # then
                    self.assertEqual(saved.kv_cache, False)
                    self.assertEqual(trained.uses_kv_cache(), False)
                    self.assertEqual(restored.uses_kv_cache(), False)
                    self.assertEqual(
                        (saved.thin_film_materials, saved.substrate_materials),
                        (["Ge"], ["Si"]),
                    )
                    support = torch.zeros_like(before.material_logits, dtype=torch.bool)
                    support[0, 0, air] = True
                    support[0, 1, ge] = True
                    support[0, 2, [si, ge]] = True
                    support[0, 3, end] = True
                    torch.testing.assert_close(
                        before.material_logits.isfinite(), support
                    )
                    torch.testing.assert_close(
                        after.material_logits, before.material_logits
                    )
                    torch.testing.assert_close(after.thickness_mu, before.thickness_mu)
                    torch.testing.assert_close(
                        after.thickness_kappa, before.thickness_kappa
                    )
                    torch.testing.assert_close(after.value, before.value)
                    torch.testing.assert_close(
                        trained.rta_mean.cpu(),
                        torch.as_tensor(statistics.rta_mean).float(),
                    )
                    torch.testing.assert_close(
                        trained.rta_std.cpu(),
                        torch.as_tensor(statistics.rta_std).float(),
                    )
                    self.assertEqual(trained.transformer_norm_style, "pre")
