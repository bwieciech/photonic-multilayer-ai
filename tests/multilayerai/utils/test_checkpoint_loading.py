import os
import pickle
import tempfile
import unittest

import numpy as np
import torch

from multilayerai.utils.checkpoint_loading import (
    LEGACY_NUMPY_RNG_STATE_GLOBALS,
    load_checkpoint_file,
)
from tests.multilayerai.testutils.unsafe_checkpoint_payload import (
    UnsafeCheckpointPayload,
)


class TestLoadCheckpointFile(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint_path = os.path.join(self.temp_dir.name, "checkpoint.pth")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_checkpoint_file_reads_tensors_and_legacy_numpy_rng_state(
        self,
    ) -> None:
        # given
        np.random.seed(7)
        legacy_numpy_state = np.random.get_state()
        torch.save(
            {
                "model_state_dict": {"weight": torch.arange(3.0)},
                "rng_state": {"numpy": legacy_numpy_state},
            },
            self.checkpoint_path,
        )

        # when
        checkpoint = load_checkpoint_file(
            self.checkpoint_path, map_location=torch.device("cpu")
        )

        # then
        loaded_weight = checkpoint["model_state_dict"]["weight"]
        torch.testing.assert_close(loaded_weight, torch.arange(3.0))
        self.assertEqual(loaded_weight.device, torch.device("cpu"))
        loaded_numpy_state = checkpoint["rng_state"]["numpy"]
        self.assertEqual(loaded_numpy_state[0], "MT19937")
        np.testing.assert_array_equal(loaded_numpy_state[1], legacy_numpy_state[1])
        self.assertEqual(loaded_numpy_state[1].dtype, np.uint32)
        self.assertEqual(tuple(loaded_numpy_state[2:]), legacy_numpy_state[2:])

    def test_load_checkpoint_file_rejects_arbitrary_pickled_objects(self) -> None:
        # given
        torch.save({"payload": UnsafeCheckpointPayload(3)}, self.checkpoint_path)

        # when & then
        with self.assertRaises(pickle.UnpicklingError):
            load_checkpoint_file(self.checkpoint_path, map_location="cpu")

    def test_load_checkpoint_file_rejects_non_mapping_payload(self) -> None:
        # given
        torch.save([torch.ones(1)], self.checkpoint_path)

        # when & then
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint payload type"):
            load_checkpoint_file(self.checkpoint_path, map_location="cpu")

    def test_load_checkpoint_file_keeps_numpy_reconstructors_out_of_global_allowlist(
        self,
    ) -> None:
        # given
        torch.save({"rng_state": np.random.get_state()}, self.checkpoint_path)

        # when
        load_checkpoint_file(self.checkpoint_path, map_location="cpu")

        # then
        allowed_globals = torch.serialization.get_safe_globals()
        for global_object in LEGACY_NUMPY_RNG_STATE_GLOBALS:
            self.assertNotIn(global_object, allowed_globals)
        with self.assertRaises(pickle.UnpicklingError):
            torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    unittest.main()
