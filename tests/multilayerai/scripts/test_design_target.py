import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.scripts.design_target import design_target, read_target_csv
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from multilayerai.utils.tmm import compute_rta_norm
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.training.per_target.support import build_tiny_source_checkpoint


class TestDesignTarget(unittest.TestCase):
    def test_best_of_n_design_can_be_resimulated_from_returned_stack(self):
        dataset_path, indices_dir = map(Path, get_test_asset_paths())
        with RTADataset(
            str(dataset_path),
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            wavelengths = dataset.wavelengths_um
        reflectance = np.linspace(0.05, 0.50, len(wavelengths))
        target = np.column_stack(
            (reflectance, 0.1 * np.ones_like(reflectance), 0.9 - reflectance)
        )

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            torch.manual_seed(12)
            checkpoint = Path(build_tiny_source_checkpoint(str(run)))
            csv = run / "target.csv"
            np.savetxt(
                csv,
                np.column_stack((wavelengths, target)),
                delimiter=",",
                header="wavelength_um,R,T,A",
                comments="",
            )
            options = dict(
                run_dir=run,
                dataset_path=dataset_path,
                refractive_indices_dir=indices_dir,
                target_csv=csv,
                checkpoint_filename=checkpoint.name,
                decode="stochastic",
                num_samples=6,
                seed=5,
                device="cpu",
            )
            with patch.object(
                RTADataset,
                "_prepopulate_cache",
                side_effect=AssertionError(
                    "single-target design must stream from disk"
                ),
            ):
                raw = design_target(**options)
                best = design_target(**options, polish_steps=4)
        self.assertGreater(best["valid_candidates"], 1)
        self.assertLessEqual(best["mae"], raw["mae"])
        self.assertLessEqual(best["mae"], best["raw_mae"])
        indices = RefractiveIndexInfoCsvParser.build_refractive_index_map(
            str(indices_dir)
        )
        indices["Air"] = lambda wavelength_um: 1.00027
        materials = [
            best["incident_medium"],
            *(layer["material"] for layer in best["layers"]),
            best["substrate"],
        ]
        thicknesses = [
            np.inf,
            *(layer["thickness_um"] for layer in best["layers"]),
            np.inf,
        ]
        reconstructed = compute_rta_norm(
            np.asarray([[indices[alias] for alias in materials]], dtype=object),
            np.asarray([thicknesses]),
            wavelengths,
            device="cpu",
        )[0]
        np.testing.assert_allclose(reconstructed, best["simulated_rta"], atol=1e-10)
        self.assertAlmostEqual(np.abs(reconstructed - target).mean(), best["mae"])

    def test_rejects_shifted_grid_and_nonconserving_spectrum(self):
        grid = np.array([3.0, 4.0])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "target.csv"
            path.write_text("wavelength_um,R,T,A\n3,0.3,0.3,0.4\n4.1,0.1,0.2,0.7\n")
            with self.assertRaisesRegex(ValueError, "wavelength grid"):
                read_target_csv(path, grid)
            path.write_text("wavelength_um,R,T,A\n3,0.3,0.3,0.8\n4,0.1,0.2,0.7\n")
            with self.assertRaisesRegex(ValueError, "summing to one"):
                read_target_csv(path, grid)


if __name__ == "__main__":
    unittest.main()
