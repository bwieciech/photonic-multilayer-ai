from dataclasses import dataclass
from typing import Tuple

from multilayerai.targets.parameter_bounds import ParameterRange

EXISTING_MATERIAL_ALIASES = frozenset(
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
    }
)
SALISBURY_TOP_MATERIAL_ALIASES = frozenset({"Ag", "TiN"})
SALISBURY_SPACER_MATERIAL_ALIASES = frozenset({"Ge", "Si"})
SALISBURY_BACK_MATERIAL_ALIASES = frozenset({"Ag", "Al"})
MULTI_CAVITY_METAL_MATERIAL_ALIASES = frozenset({"Ag", "TiN"})
MULTI_CAVITY_SPACER_MATERIAL_ALIASES = frozenset({"Ge", "Si", "ZnSe"})
MULTI_CAVITY_BACK_MATERIAL_ALIASES = frozenset({"Ag", "Al"})
TAMM_HIGH_INDEX_MATERIAL_ALIASES = frozenset({"Ge"})
TAMM_LOW_INDEX_MATERIAL_ALIASES = frozenset({"ZnSe"})
TAMM_BACK_MATERIAL_ALIASES = frozenset({"Ag"})


@dataclass(frozen=True)
class IntegerChoices:
    choices: Tuple[int, ...]


@dataclass(frozen=True)
class MaterialChoices:
    choices: Tuple[str, ...]


@dataclass(frozen=True)
class SalisburyParameterBounds:
    center_wavelength_um: ParameterRange = ParameterRange(3.5, 13.0)
    top_materials: MaterialChoices = MaterialChoices(("Ag", "TiN"))
    spacer_materials: MaterialChoices = MaterialChoices(("Si", "Ge"))
    back_materials: MaterialChoices = MaterialChoices(("Ag", "Al"))
    ag_top_thickness_um: ParameterRange = ParameterRange(0.005, 0.020)
    tin_top_thickness_um: ParameterRange = ParameterRange(0.010, 0.080)
    back_thickness_um: ParameterRange = ParameterRange(0.10, 0.50)
    spacer_jitter: ParameterRange = ParameterRange(0.90, 1.10)


@dataclass(frozen=True)
class MultiCavityParameterBounds:
    center_wavelength_um: ParameterRange = ParameterRange(3.5, 13.0)
    cavity_counts: IntegerChoices = IntegerChoices((1, 2, 3))
    metal_materials: MaterialChoices = MaterialChoices(("Ag", "TiN"))
    spacer_materials: MaterialChoices = MaterialChoices(("Si", "Ge", "ZnSe"))
    back_materials: MaterialChoices = MaterialChoices(("Ag", "Al"))
    metal_thickness_um: ParameterRange = ParameterRange(0.010, 0.080)
    back_thickness_um: ParameterRange = ParameterRange(0.10, 0.50)
    detuning_fraction: ParameterRange = ParameterRange(0.05, 0.15)
    spacer_jitter: ParameterRange = ParameterRange(0.90, 1.10)


@dataclass(frozen=True)
class TammParameterBounds:
    center_wavelength_um: ParameterRange = ParameterRange(3.5, 4.2)
    pair_counts: IntegerChoices = IntegerChoices((3, 4, 5, 6))
    high_index_materials: MaterialChoices = MaterialChoices(("Ge",))
    low_index_materials: MaterialChoices = MaterialChoices(("ZnSe",))
    back_materials: MaterialChoices = MaterialChoices(("Ag",))
    back_thickness_um: ParameterRange = ParameterRange(0.10, 0.45)
    thickness_jitter: ParameterRange = ParameterRange(0.90, 1.10)


@dataclass(frozen=True)
class F7ParameterBounds:
    template_ids: IntegerChoices = IntegerChoices((0, 1, 2))
    salisbury: SalisburyParameterBounds = SalisburyParameterBounds()
    multi_cavity: MultiCavityParameterBounds = MultiCavityParameterBounds()
    tamm: TammParameterBounds = TammParameterBounds()
