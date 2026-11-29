import unittest

from multilayerai.configuration.material_roles import resolve_material_aliases
from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)


class TestMaterialRoles(unittest.TestCase):
    def test_omitted_lists_select_all_eligible_vocabulary_entries(self) -> None:
        # given
        vocabulary = ["Ge", "Air", "Si"]

        # when
        films = resolve_material_aliases(None, vocabulary, field="thin_film_materials")
        substrates = resolve_material_aliases(
            None, vocabulary, field="substrate_materials"
        )

        # then
        self.assertEqual(films, ["Ge", "Si"])
        self.assertEqual(substrates, ["Ge", "Air", "Si"])

    def test_explicit_aliases_follow_vocabulary_order_in_both_roles(self) -> None:
        # given
        vocabulary = ["Ge", "Air", "Si", "LZOS%20K108"]

        # when
        films = resolve_material_aliases(
            ["Si", "Ge"], iter(vocabulary), field="thin_film_materials"
        )
        substrates = resolve_material_aliases(
            ["LZOS%20K108", "Air", "Ge"], vocabulary, field="substrate_materials"
        )

        # then
        self.assertEqual(films, ["Ge", "Si"])
        self.assertEqual(substrates, ["Ge", "Air", "LZOS%20K108"])

    def test_invalid_role_lists_report_the_field_and_error(self) -> None:
        # given
        cases = (
            ("thin_film_materials", "Si", "non-empty list"),
            ("thin_film_materials", ["Si", "Air"], "Air"),
            ("substrate_materials", [], "non-empty list"),
            ("substrate_materials", ["Ge", "Ge"], "duplicate"),
            ("thin_film_materials", ["Ge", 2], "non-empty material alias strings"),
            ("substrate_materials", ["  "], "non-empty material alias strings"),
            ("substrate_materials", ["ge"], "unknown material aliases.*ge"),
            (
                "thin_film_materials",
                ["LZOS K108"],
                "unknown material aliases.*LZOS K108",
            ),
        )

        # when / then
        for field, values, error in cases:
            with (
                self.subTest(field=field, values=values),
                self.assertRaisesRegex(ValueError, f"{field}.*{error}"),
            ):
                resolve_material_aliases(
                    values, ["Air", "Si", "Ge", "LZOS%20K108"], field=field
                )

    def test_inverse_configuration_resolves_each_role_against_the_saved_token_ids(
        self,
    ) -> None:
        # given
        vocabulary = {"Ge": 4, "Air": 7, "Si": 2, "LZOS%20K108": 9}
        base = dict(dataset_path=None, refractive_indices_dir=None, output_path=None)
        cases = (
            ({}, (None, None)),
            ({"thin_film_materials": ["Si", "Ge"]}, ([4, 2], None)),
            ({"substrate_materials": ["Air"]}, (None, [7])),
            (
                {
                    "thin_film_materials": ["Si"],
                    "substrate_materials": ["LZOS%20K108", "Si"],
                },
                ([2], [2, 9]),
            ),
        )
        # when / then
        for fields, expected in cases:
            with self.subTest(fields=fields):
                config = TransformerInverseDesignerTrainingConfiguration.from_dict(
                    base | fields
                )
                self.assertEqual(
                    config.resolve_material_role_indices(vocabulary), expected
                )
        for field, alias in (
            ("thin_film_materials", "Air"),
            ("substrate_materials", "Unknown"),
        ):
            config = TransformerInverseDesignerTrainingConfiguration.from_dict(
                base | {field: [alias]}
            )
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, rf"^{field}\b.*{alias}"),
            ):
                config.resolve_material_role_indices(vocabulary)
