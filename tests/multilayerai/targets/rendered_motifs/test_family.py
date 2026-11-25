import unittest
from dataclasses import replace
from typing import Dict, Union
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets import F7RenderedMotifFamily as PublicF7RenderedMotifFamily
from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    EXISTING_MATERIAL_ALIASES,
    F7ParameterBounds,
    IntegerChoices,
    MaterialChoices,
    MultiCavityParameterBounds,
    SalisburyParameterBounds,
    TammParameterBounds,
)
from multilayerai.targets.rendered_motifs.family import F7RenderedMotifFamily
from multilayerai.targets.target_families import HARD_VARIANT, SMOOTH_VARIANT
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


def build_salisbury_params() -> Dict[str, Union[float, int]]:
    return {
        "template_id": 0,
        "center": 4.0,
        "top_material_index": 1,
        "spacer_material_index": 1,
        "back_material_index": 0,
        "layer_0_um": 0.01,
        "layer_1_um": 0.25,
        "layer_2_um": 0.10,
    }


def build_multi_cavity_params() -> Dict[str, Union[float, int]]:
    return {
        "template_id": 1,
        "center": 6.0,
        "cavity_count": 2,
        "metal_material_index": 0,
        "spacer_material_index": 1,
        "back_material_index": 1,
        "detuning_fraction": 0.1,
        "layer_0_um": 0.04,
        "layer_1_um": 0.20,
        "layer_2_um": 0.04,
        "layer_3_um": 0.25,
        "layer_4_um": 0.20,
    }


def build_tamm_params() -> Dict[str, Union[float, int]]:
    params: Dict[str, Union[float, int]] = {
        "template_id": 2,
        "center": 4.0,
        "pair_count": 3,
        "high_material_index": 0,
        "low_material_index": 0,
        "back_material_index": 0,
    }
    thicknesses_um = (0.25, 0.45, 0.24, 0.50, 0.23, 0.48, 0.26, 0.20)
    for layer_index, thickness_um in enumerate(thicknesses_um):
        params[f"layer_{layer_index}_um"] = thickness_um
    return params


class TestF7RenderedMotifFamily(unittest.TestCase):
    def setUp(self) -> None:
        self.wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)
        self.refractive_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ag": (0.15, 4.5),
                "Al": (0.40, 5.0),
                "TiN": (2.0, 4.0),
                "Si": (3.4, 0.0),
                "Ge": (4.0, 0.0),
                "ZnSe": (2.4, 0.0),
            }
        )
        self.addCleanup(self.refractive_indices.cleanup)
        self.family = F7RenderedMotifFamily(
            refractive_indices_dir=self.refractive_indices.name,
        )

    def assert_target_is_physical(self, target_rta: NDArray[np.float32]) -> None:
        self.assertEqual(target_rta.shape, (111, 3))
        self.assertEqual(target_rta.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(target_rta)))
        self.assertTrue(np.all(target_rta >= -1e-6))
        self.assertTrue(np.all(target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_rta.sum(axis=1),
            np.ones(111, dtype=np.float32),
            atol=1e-6,
            rtol=0.0,
        )

    def test_initialization_exposes_public_defaults_and_required_materials(
        self,
    ) -> None:
        # given / when
        parameter_bounds = self.family.parameter_bounds

        # then
        self.assertIs(PublicF7RenderedMotifFamily, F7RenderedMotifFamily)
        self.assertEqual(self.family.name, "F7")
        self.assertEqual(self.family.device, "cpu")
        self.assertFalse(self.family.supports_hard_edge_pairing)
        self.assertEqual(
            parameter_bounds,
            F7ParameterBounds(
                template_ids=IntegerChoices((0, 1, 2)),
                salisbury=SalisburyParameterBounds(
                    center_wavelength_um=ParameterRange(3.5, 13.0),
                    top_materials=MaterialChoices(("Ag", "TiN")),
                    spacer_materials=MaterialChoices(("Si", "Ge")),
                    back_materials=MaterialChoices(("Ag", "Al")),
                    ag_top_thickness_um=ParameterRange(0.005, 0.020),
                    tin_top_thickness_um=ParameterRange(0.010, 0.080),
                    back_thickness_um=ParameterRange(0.10, 0.50),
                    spacer_jitter=ParameterRange(0.90, 1.10),
                ),
                multi_cavity=MultiCavityParameterBounds(
                    center_wavelength_um=ParameterRange(3.5, 13.0),
                    cavity_counts=IntegerChoices((1, 2, 3)),
                    metal_materials=MaterialChoices(("Ag", "TiN")),
                    spacer_materials=MaterialChoices(("Si", "Ge", "ZnSe")),
                    back_materials=MaterialChoices(("Ag", "Al")),
                    metal_thickness_um=ParameterRange(0.010, 0.080),
                    back_thickness_um=ParameterRange(0.10, 0.50),
                    detuning_fraction=ParameterRange(0.05, 0.15),
                    spacer_jitter=ParameterRange(0.90, 1.10),
                ),
                tamm=TammParameterBounds(
                    center_wavelength_um=ParameterRange(3.5, 4.2),
                    pair_counts=IntegerChoices((3, 4, 5, 6)),
                    high_index_materials=MaterialChoices(("Ge",)),
                    low_index_materials=MaterialChoices(("ZnSe",)),
                    back_materials=MaterialChoices(("Ag",)),
                    back_thickness_um=ParameterRange(0.10, 0.45),
                    thickness_jitter=ParameterRange(0.90, 1.10),
                ),
            ),
        )
        self.assertEqual(
            self.family._required_material_aliases(),
            {"Air", "Ag", "Al", "TiN", "Si", "Ge", "ZnSe"},
        )
        self.assertEqual(
            EXISTING_MATERIAL_ALIASES,
            {
                "Ag",
                "Air",
                "Al",
                "Al2O3",
                "AlN",
                "Au",
                "Ge",
                "HfO2",
                "LZOS%20K108",
                "MgF2",
                "Si",
                "Si3N4",
                "SiO2",
                "Ta2O5",
                "TiN",
                "TiO2",
                "ZnSe",
            },
        )
        self.assertIn("Air", self.family.refractive_indices_by_alias)

    def test_salisbury_only_initialization_requires_only_enabled_materials(
        self,
    ) -> None:
        # given
        refractive_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={"Ag": (0.15, 4.5), "Ge": (4.0, 0.0)}
        )
        self.addCleanup(refractive_indices.cleanup)
        defaults = F7ParameterBounds()
        parameter_bounds = replace(
            defaults,
            template_ids=IntegerChoices((0,)),
            salisbury=replace(
                defaults.salisbury,
                top_materials=MaterialChoices(("Ag",)),
                spacer_materials=MaterialChoices(("Ge",)),
                back_materials=MaterialChoices(("Ag",)),
            ),
        )

        # when
        family = F7RenderedMotifFamily(
            refractive_indices_dir=refractive_indices.name,
            parameter_bounds=parameter_bounds,
        )

        # then
        self.assertEqual(family._required_material_aliases(), {"Air", "Ag", "Ge"})
        self.assertEqual(
            set(family.refractive_indices_by_alias),
            {"Air", "Ag", "Ge"},
        )

    def test_sampling_dispatches_all_templates_and_is_deterministic(self) -> None:
        # given
        first_rng = np.random.default_rng(2026)
        second_rng = np.random.default_rng(2026)

        # when
        first_samples = [self.family.sample_params(first_rng) for _ in range(128)]
        second_samples = [self.family.sample_params(second_rng) for _ in range(128)]

        # then
        self.assertEqual(first_samples, second_samples)
        self.assertEqual(
            {int(params["template_id"]) for params in first_samples},
            {0, 1, 2},
        )
        for params in first_samples:
            self.assertEqual(
                self.family.build_structure(dict(params)),
                self.family.build_structure(params),
            )

    def test_default_sampling_respects_every_template_constraint(self) -> None:
        # given
        rng = np.random.default_rng(2027)

        # when
        samples = [self.family.sample_params(rng) for _ in range(256)]

        # then
        for params in samples:
            template_id = int(params["template_id"])
            if template_id == 0:
                top_material_index = int(params["top_material_index"])
                top_bounds = (
                    (0.005, 0.020) if top_material_index == 0 else (0.010, 0.080)
                )
                self.assertTrue(3.5 <= float(params["center"]) <= 13.0)
                self.assertTrue(
                    top_bounds[0] <= float(params["layer_0_um"]) <= top_bounds[1]
                )
                self.assertIn(int(params["spacer_material_index"]), (0, 1))
                self.assertIn(int(params["back_material_index"]), (0, 1))
                self.assertTrue(0.10 <= float(params["layer_2_um"]) <= 0.50)
            elif template_id == 1:
                cavity_count = int(params["cavity_count"])
                self.assertTrue(3.5 <= float(params["center"]) <= 13.0)
                self.assertIn(cavity_count, (1, 2, 3))
                self.assertTrue(0.05 <= float(params["detuning_fraction"]) <= 0.15)
                for layer_index in range(0, 2 * cavity_count, 2):
                    self.assertTrue(
                        0.010 <= float(params[f"layer_{layer_index}_um"]) <= 0.080
                    )
                self.assertTrue(
                    0.10 <= float(params[f"layer_{2 * cavity_count}_um"]) <= 0.50
                )
            else:
                pair_count = int(params["pair_count"])
                self.assertEqual(template_id, 2)
                self.assertTrue(3.5 <= float(params["center"]) <= 4.2)
                self.assertIn(pair_count, (3, 4, 5, 6))
                for layer_index in range(2 * pair_count + 2):
                    self.assertTrue(
                        0.01 <= float(params[f"layer_{layer_index}_um"]) <= 0.50
                    )

    def test_sampling_rejects_an_unsupported_configured_template(self) -> None:
        # given
        with patch(
            "multilayerai.targets.rendered_motifs.family.sample_integer_choice",
            return_value=99,
        ):
            # when / then
            with self.assertRaisesRegex(
                ValueError,
                "Unsupported rendered motif template_id=99.",
            ):
                self.family.sample_params(np.random.default_rng(1))

    def test_build_structure_rejects_missing_fractional_and_unknown_template_ids(
        self,
    ) -> None:
        # given / when / then
        with self.assertRaisesRegex(
            ValueError,
            "Missing rendered motif parameter: template_id.",
        ):
            self.family.build_structure({})
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            self.family.build_structure({"template_id": 0.5})
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported rendered motif template_id=7.",
        ):
            self.family.build_structure({"template_id": 7})

    def test_render_batch_calls_tmm_once_for_variable_length_structures(self) -> None:
        # given
        params_batch = [
            build_salisbury_params(),
            build_multi_cavity_params(),
            build_tamm_params(),
        ]
        expected_rta = np.empty((3, 111, 3), dtype=float)
        expected_rta[0, :, :] = (0.10, 0.20, 0.70)
        expected_rta[1, :, :] = (0.30, 0.40, 0.30)
        expected_rta[2, :, :] = (0.60, 0.10, 0.30)
        refractive_indices = np.empty((3, 10), dtype=object)
        thicknesses = np.zeros((3, 10), dtype=float)

        # when
        with patch(
            "multilayerai.targets.rendered_motifs.family."
            "preprocess_differing_length_sequences_for_tmm",
            return_value=(refractive_indices, thicknesses),
        ) as preprocess_for_tmm:
            with patch(
                "multilayerai.targets.rendered_motifs.family.compute_rta_norm",
                return_value=expected_rta,
            ) as compute_rta_norm:
                target_rta_batch = self.family.render_batch(
                    wavelengths_um=self.wavelengths_um,
                    params_batch=params_batch,
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

        # then
        preprocess_for_tmm.assert_called_once_with(
            alias_sequences=[
                ("Air", "TiN", "Ge", "Ag", "Air"),
                ("Air", "Ag", "Ge", "Ag", "Ge", "Al", "Air"),
                (
                    "Air",
                    "Ge",
                    "ZnSe",
                    "Ge",
                    "ZnSe",
                    "Ge",
                    "ZnSe",
                    "Ge",
                    "Ag",
                    "Air",
                ),
            ],
            thickness_sequences=[
                (np.inf, 0.01, 0.25, 0.10, np.inf),
                (np.inf, 0.04, 0.20, 0.04, 0.25, 0.20, np.inf),
                (
                    np.inf,
                    0.25,
                    0.45,
                    0.24,
                    0.50,
                    0.23,
                    0.48,
                    0.26,
                    0.20,
                    np.inf,
                ),
            ],
            refractive_indices_by_alias=self.family.refractive_indices_by_alias,
        )
        compute_rta_norm.assert_called_once()
        call_kwargs = compute_rta_norm.call_args.kwargs
        self.assertIs(call_kwargs["n_funcs"], refractive_indices)
        self.assertIs(call_kwargs["d_lists"], thicknesses)
        self.assertEqual(call_kwargs["device"], "cpu")
        self.assertIs(call_kwargs["wavelengths_um"], self.wavelengths_um)
        self.assertEqual(target_rta_batch.shape, (3, 111, 3))
        self.assertEqual(target_rta_batch.dtype, np.float32)
        np.testing.assert_array_equal(
            target_rta_batch,
            expected_rta.astype(np.float32),
        )

    def test_real_batched_rendering_returns_physical_spectra_for_all_templates(
        self,
    ) -> None:
        # given
        params_batch = [
            build_salisbury_params(),
            build_multi_cavity_params(),
            build_tamm_params(),
        ]

        # when
        target_rta_batch = self.family.render_batch(
            wavelengths_um=self.wavelengths_um,
            params_batch=params_batch,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(target_rta_batch.shape, (3, 111, 3))
        for target_rta in target_rta_batch:
            self.assert_target_is_physical(target_rta)

    def test_sample_target_returns_reconstructable_metadata(self) -> None:
        # given
        params = build_salisbury_params()
        mocked_rta = np.full((1, 111, 3), 1.0 / 3.0, dtype=float)

        # when
        with patch.object(self.family, "sample_params", return_value=params):
            with patch(
                "multilayerai.targets.rendered_motifs.family.compute_rta_norm",
                return_value=mocked_rta,
            ):
                sample = self.family.sample_target(
                    wavelengths_um=self.wavelengths_um,
                    rng=np.random.default_rng(17),
                )

        # then
        self.assertEqual(sample.family_name, "F7")
        self.assertEqual(sample.params, params)
        self.assertEqual(sample.metadata, params)
        self.assertIsNot(sample.metadata, sample.params)
        self.assertEqual(sample.variant, SMOOTH_VARIANT)
        self.assertEqual(sample.pair_id, -1)
        self.assert_target_is_physical(sample.target_rta)
        self.assertEqual(
            self.family.build_structure(sample.metadata),
            self.family.build_structure(sample.params),
        )

    def test_public_sample_target_is_deterministic_for_every_template(self) -> None:
        # given / when / then
        for template_id in (0, 1, 2):
            with self.subTest(template_id=template_id):
                family = F7RenderedMotifFamily(
                    refractive_indices_dir=self.refractive_indices.name,
                    parameter_bounds=F7ParameterBounds(
                        template_ids=IntegerChoices((template_id,))
                    ),
                )
                first_sample = family.sample_target(
                    wavelengths_um=self.wavelengths_um,
                    rng=np.random.default_rng(3030),
                )
                second_sample = family.sample_target(
                    wavelengths_um=self.wavelengths_um,
                    rng=np.random.default_rng(3030),
                )
                self.assertEqual(first_sample.params, second_sample.params)
                self.assertEqual(first_sample.metadata, second_sample.metadata)
                np.testing.assert_array_equal(
                    first_sample.target_rta,
                    second_sample.target_rta,
                )

    def test_render_batch_handles_empty_input_and_rejects_edge_controls(self) -> None:
        # given / when
        empty_rta = self.family.render_batch(
            wavelengths_um=self.wavelengths_um,
            params_batch=[],
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(empty_rta.shape, (0, 111, 3))
        self.assertEqual(empty_rta.dtype, np.float32)
        with self.assertRaisesRegex(ValueError, "does not accept w"):
            self.family.render_batch(
                wavelengths_um=self.wavelengths_um,
                params_batch=[],
                variant=SMOOTH_VARIANT,
                w=0.1,
            )
        with self.assertRaisesRegex(ValueError, "supports only variant=SMOOTH"):
            self.family.render_batch(
                wavelengths_um=self.wavelengths_um,
                params_batch=[],
                variant=HARD_VARIANT,
                w=None,
            )

    def test_render_rejects_tmm_output_with_wrong_shape(self) -> None:
        # given
        invalid_rta = np.full((1, 110, 3), 1.0 / 3.0, dtype=float)

        # when / then
        with patch(
            "multilayerai.targets.rendered_motifs.family.compute_rta_norm",
            return_value=invalid_rta,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "F7 simulated RTA must have shape",
            ):
                self.family.render(
                    wavelengths_um=self.wavelengths_um,
                    params=build_salisbury_params(),
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

    def test_init_preserves_injected_bounds_and_rejects_missing_materials(self) -> None:
        # given
        parameter_bounds = F7ParameterBounds(
            salisbury=SalisburyParameterBounds(
                center_wavelength_um=ParameterRange(7.0, 8.0)
            )
        )
        incomplete_map = {
            "Air": lambda wavelength_um: 1.00027,
            "Ag": lambda wavelength_um: 0.15 + 4.5j,
        }

        # when
        family = F7RenderedMotifFamily(
            refractive_indices_dir=self.refractive_indices.name,
            parameter_bounds=parameter_bounds,
        )

        # then
        self.assertIs(family.parameter_bounds, parameter_bounds)
        with patch(
            "multilayerai.targets.rendered_motifs.family."
            "RefractiveIndexInfoCsvParser.build_refractive_index_map",
            return_value=incomplete_map,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Missing refractive index aliases required for F7",
            ):
                F7RenderedMotifFamily(
                    refractive_indices_dir=self.refractive_indices.name,
                )

    def test_init_preserves_an_existing_air_refractive_index(self) -> None:
        # given
        air_refractive_index = lambda wavelength_um: 1.0
        complete_map = {
            "Air": air_refractive_index,
            "Ag": lambda wavelength_um: 0.15 + 4.5j,
            "Al": lambda wavelength_um: 0.40 + 5.0j,
            "TiN": lambda wavelength_um: 2.0 + 4.0j,
            "Si": lambda wavelength_um: 3.4,
            "Ge": lambda wavelength_um: 4.0,
            "ZnSe": lambda wavelength_um: 2.4,
        }

        # when
        with patch(
            "multilayerai.targets.rendered_motifs.family."
            "RefractiveIndexInfoCsvParser.build_refractive_index_map",
            return_value=complete_map,
        ):
            family = F7RenderedMotifFamily(
                refractive_indices_dir=self.refractive_indices.name,
            )

        # then
        self.assertIs(
            family.refractive_indices_by_alias["Air"],
            air_refractive_index,
        )


if __name__ == "__main__":
    unittest.main()
