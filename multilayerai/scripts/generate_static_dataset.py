import argparse
from contextlib import closing, nullcontext
import glob
import json
import os.path
from collections import Counter
from dataclasses import asdict
from functools import partial
from typing import Callable, Dict, Collection, Tuple, List

import faiss
import h5py
import numpy as np
import torch.cuda
from numpy.typing import NDArray

from multilayerai.configuration import DatasetConfiguration
from multilayerai.configuration.dataset_configuration import MaterialConfiguration
from multilayerai.configuration.material_roles import resolve_material_aliases
from multilayerai.dataset.static_split_plan import (
    build_layer_quotas,
    shuffle_split_labels,
)
from multilayerai.dataset.static_writer import (
    StaticSplitWriter,
    create_dataset_file_if_missing,
    write_data as write_data,
)
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.tmm_vectorized.tmm_vectorized import unpolarized_RT_vec
from multilayerai.utils.atomic import atomic_output_path
from multilayerai.utils.padding import pad_with
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser

DATASET_FILENAME = "dataset.hdf5"
MAX_CONSECUTIVE_REJECTED_BATCHES = 100


def prepare_output_dataset_path(output_dir: str) -> str:
    dataset_path = os.path.join(output_dir, DATASET_FILENAME)
    if os.path.exists(dataset_path):
        raise FileExistsError(
            f"{dataset_path} already exists. Each run writes all splits to this "
            "file, so delete it or choose another output_dir before regenerating."
        )
    if len(output_dir) > 0:
        os.makedirs(output_dir, exist_ok=True)
    return dataset_path


def sample_structure(
    available_material_configurations_by_alias: Dict[str, MaterialConfiguration],
    materials_to_indices: Dict[str, int],
    chosen_materials: Collection[str],
    num_layers: int,
    rng: np.random.Generator | None = None,
) -> Tuple[List[int], List[Callable[[float], complex]], List[float]]:
    chosen_materials_no_air = [
        material for material in chosen_materials if material != "Air"
    ]
    if len(chosen_materials_no_air) == 0:
        raise ValueError("chosen_materials must contain at least one non-Air material.")

    random = np.random if rng is None else rng
    output_materials = []
    output_refractive_indices = []
    output_thicknesses = []
    prev_material = None
    while len(output_materials) < num_layers:
        material = random.choice(chosen_materials_no_air)
        if prev_material is not None and material == prev_material:
            if len(chosen_materials_no_air) > 1:
                continue
        thickness = random.uniform(
            available_material_configurations_by_alias[material].thickness_um_lo,
            available_material_configurations_by_alias[material].thickness_um_hi,
        )
        output_materials.append(materials_to_indices[material])
        output_refractive_indices.append(
            available_material_configurations_by_alias[
                material
            ].refractive_index_function
        )
        output_thicknesses.append(thickness)
        prev_material = material
    return output_materials, output_refractive_indices, output_thicknesses


def resolve_sampling_materials(
    config: DatasetConfiguration, available_materials_aliases: List[str]
) -> Tuple[List[str], List[str]]:
    films = resolve_material_aliases(
        config.thin_film_materials,
        available_materials_aliases,
        field="thin_film_materials",
    )
    substrates = resolve_material_aliases(
        config.substrate_materials,
        available_materials_aliases,
        field="substrate_materials",
    )
    return films, substrates


def simulate_structure_batch(
    dataset_config: DatasetConfiguration,
    available_materials_configurations_by_alias: Dict[str, MaterialConfiguration],
    materials_to_indices: Dict[str, int],
    available_materials_aliases: List[str],
    wavelengths_um: Collection[float],
    num_layers: int,
    chunk_length: int,
    rng: np.random.Generator,
) -> Tuple[NDArray[int], NDArray[float], NDArray[float]]:
    finite_aliases, substrate_aliases = resolve_sampling_materials(
        dataset_config, available_materials_aliases
    )
    minimum = dataset_config.num_materials_lo
    maximum = dataset_config.num_materials_hi
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or not 1 <= minimum <= maximum <= len(finite_aliases)
    ):
        raise ValueError(
            "Expected 1 <= num_materials_lo <= num_materials_hi <= the number "
            f"of thin_film_materials ({len(finite_aliases)})."
        )
    num_materials = rng.integers(minimum, maximum + 1, chunk_length)
    (
        structures_materials,
        structures_refractive_indices,
        structures_thicknesses,
    ) = list(
        zip(
            *[
                sample_structure(
                    available_materials_configurations_by_alias,
                    materials_to_indices,
                    rng.choice(
                        finite_aliases,
                        num_materials_example,
                        replace=False,
                    ),
                    num_layers,
                    rng=rng,
                )
                for num_materials_example in num_materials
            ]
        )
    )
    inf_layer_aliases = rng.choice(
        substrate_aliases,
        size=len(structures_materials),
    )
    structures_materials = pad_with(
        np.array(structures_materials),
        l_element=materials_to_indices["Air"],
        r_element=np.array(
            [materials_to_indices[alias] for alias in inf_layer_aliases]
        )[..., np.newaxis],
    )
    structures_refractive_indices = pad_with(
        np.array(structures_refractive_indices),
        l_element=available_materials_configurations_by_alias[
            "Air"
        ].refractive_index_function,
        r_element=np.array(
            [
                available_materials_configurations_by_alias[
                    alias
                ].refractive_index_function
                for alias in inf_layer_aliases
            ]
        )[..., np.newaxis],
    )
    structures_thicknesses = pad_with(
        np.array(structures_thicknesses),
        l_element=np.inf,
        r_element=np.inf,
    )

    results = unpolarized_RT_vec(
        structures_refractive_indices,
        structures_thicknesses,
        0,
        wavelengths_um,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    RTA = np.stack(
        (
            results["R"].squeeze(-1),
            results["T"].squeeze(-1),
            1 - results["R"].squeeze(-1) - results["T"].squeeze(-1),
        ),
        axis=-1,
    )
    return structures_materials, structures_thicknesses, RTA


def generate_dataset(
    dataset_config: DatasetConfiguration,
    available_materials_configurations_by_alias: Dict[str, MaterialConfiguration],
    materials_to_indices: Dict[str, int],
    available_materials_aliases: List[str],
    wavelengths_um: Collection[float],
    dataset_path: str | None = None,
) -> None:
    # Check the configuration before creating a file, including for empty splits.
    resolve_sampling_materials(dataset_config, available_materials_aliases)
    if dataset_path is None:
        dataset_path = prepare_output_dataset_path(dataset_config.output_dir)
    seed = np.random.SeedSequence(dataset_config.random_seed)
    quota_rng, label_rng, layer_rng, simulation_rng = [
        np.random.default_rng(stream) for stream in seed.spawn(4)
    ]
    quotas = build_layer_quotas(dataset_config, quota_rng)
    labels = shuffle_split_labels(quotas, label_rng)
    similarity_filter = None
    if dataset_config.closest_neighbor_threshold is not None:
        similarity_filter = SpectrumSimilarityFilter(
            faiss.IndexFlatIP(3 * len(wavelengths_um)),
            dataset_config.closest_neighbor_threshold,
        )
    with (
        closing(similarity_filter) if similarity_filter is not None else nullcontext(),
        atomic_output_path(dataset_path, overwrite=False) as temporary_path,
        h5py.File(temporary_path, "w") as file,
    ):
        create_dataset_file_if_missing(
            file, wavelengths_um, dataset_config, materials_to_indices
        )
        file.attrs["generator_config_json"] = json.dumps(
            {
                **asdict(dataset_config),
                "random_seed": seed.entropy,
                "split_policy": "global_stratified_v1",
                "layer_counts_by_split": {
                    split.name: counts for split, counts in quotas.items()
                },
            }
        )
        writer = StaticSplitWriter(file, quotas, dataset_config.max_chunk_size)
        simulate = partial(
            simulate_structure_batch,
            dataset_config,
            available_materials_configurations_by_alias,
            materials_to_indices,
            available_materials_aliases,
            wavelengths_um,
            rng=simulation_rng,
        )
        fill_split_quotas(writer, labels, similarity_filter, layer_rng, simulate)
        writer.verify_counts()


def fill_split_quotas(
    writer: StaticSplitWriter,
    labels: Dict[int, NDArray[np.int8]],
    similarity_filter: SpectrumSimilarityFilter | None,
    layer_rng: np.random.Generator,
    simulate: Callable[[int, int], Tuple[NDArray[int], NDArray[float], NDArray[float]]],
) -> None:
    accepted = Counter()
    attempted = Counter()
    stalled = Counter()
    active_layers = list(labels)
    while active_layers:
        layer_rng.shuffle(active_layers)
        for layer in active_layers:
            remaining = len(labels[layer]) - accepted[layer]
            size = min(remaining, writer.chunk_size)
            materials, thicknesses, spectra = simulate(layer, size)
            attempted[layer] += size
            mask = (
                similarity_filter.accept(spectra)
                if similarity_filter is not None
                else np.ones(size, dtype=bool)
            )
            count = int(np.count_nonzero(mask))
            if count:
                start = accepted[layer]
                writer.append(
                    layer,
                    labels[layer][start : start + count],
                    materials[mask],
                    thicknesses[mask],
                    spectra[mask],
                )
                accepted[layer] += count
                stalled[layer] = 0
            elif similarity_filter is not None:
                stalled[layer] += 1
                if stalled[layer] >= MAX_CONSECUTIVE_REJECTED_BATCHES:
                    raise RuntimeError(
                        f"No spectra accepted in {stalled[layer]} consecutive batches for {layer} layers. "
                        f"Requested {len(labels[layer])}, accepted {accepted[layer]}, attempted {attempted[layer]}. "
                        f"closest_neighbor_threshold={similarity_filter.threshold}."
                    )
            print(
                f"{layer} layers: accepted {accepted[layer]}/{len(labels[layer])} after {attempted[layer]} attempts"
            )
        active_layers = [
            layer for layer in active_layers if accepted[layer] < len(labels[layer])
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate random multilayer structures and write their R/T/A spectra to HDF5."
    )
    parser.add_argument(
        "--config-path",
        required=True,
        help="Path to a dataset configuration JSON file.",
    )
    with open(parser.parse_args().config_path) as f:
        dataset_config = DatasetConfiguration.from_dict(json.load(f))
    dataset_path = prepare_output_dataset_path(dataset_config.output_dir)

    wavelengths_um = np.linspace(
        dataset_config.wavelength_um_lo,
        dataset_config.wavelength_um_hi,
        dataset_config.wavelength_points,
    )
    material_files = sorted(
        glob.glob(os.path.join(dataset_config.refractive_indices_dir, "*.csv"))
    )
    if not material_files:
        raise ValueError(
            f"No refractive-index CSV files found in {dataset_config.refractive_indices_dir!r}."
        )
    available_materials_configurations_by_alias = {}
    for file_path in material_files:
        alias = os.path.basename(file_path).split("_", 1)[0]
        if alias in available_materials_configurations_by_alias:
            raise ValueError(
                f"Multiple refractive-index tables define material {alias!r}."
            )
        refractive_index = RefractiveIndexInfoCsvParser(file_path).function
        available_materials_configurations_by_alias[alias] = MaterialConfiguration(
            alias=alias,
            refractive_index_function=refractive_index,
            has_absorbing_properties=not np.allclose(
                refractive_index(wavelengths_um).imag, 0
            ),
            thickness_um_lo=0.01,
            thickness_um_hi=0.50,
        )
    available_materials_configurations_by_alias["Air"] = MaterialConfiguration(
        "Air",
        lambda wl: 1.00027,
        has_absorbing_properties=False,
        thickness_um_lo=0.01,
        thickness_um_hi=0.50,
    )
    available_materials_aliases = list(
        available_materials_configurations_by_alias.keys()
    )
    materials_to_indices = {
        material: index
        for index, material in enumerate(
            available_materials_configurations_by_alias.keys()
        )
    }
    generate_dataset(
        dataset_config,
        available_materials_configurations_by_alias,
        materials_to_indices,
        available_materials_aliases,
        wavelengths_um,
        dataset_path=dataset_path,
    )


if __name__ == "__main__":
    main()
