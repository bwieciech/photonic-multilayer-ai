import argparse
import glob
import json
import os.path
import time
from collections import Counter
from typing import Callable, Dict, Collection, Tuple, List

import faiss
import h5py
import numpy as np
import torch.cuda
from numpy.typing import NDArray

from multilayerai.configuration import DatasetConfiguration
from multilayerai.configuration.dataset_configuration import MaterialConfiguration
from multilayerai.dataset.dataset_type import DatasetType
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
            f"{dataset_path} already exists. Each run appends both splits to this "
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
) -> Tuple[List[int], List[Callable[[float], complex]], List[float]]:
    chosen_materials_no_air = [
        material for material in chosen_materials if material != "Air"
    ]
    if len(chosen_materials_no_air) == 0:
        raise ValueError("chosen_materials must contain at least one non-Air material.")

    output_materials = []
    output_refractive_indices = []
    output_thicknesses = []
    prev_material = None
    while len(output_materials) < num_layers:
        material = np.random.choice(chosen_materials_no_air)
        if prev_material is not None and material == prev_material:
            if len(chosen_materials_no_air) > 1:
                continue
        thickness = np.random.uniform(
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


def generate_dataset(
    dataset_type: DatasetType,
    dataset_config: DatasetConfiguration,
    available_materials_configurations_by_alias: Dict[str, MaterialConfiguration],
    materials_to_indices: Dict[str, int],
    available_materials_aliases: List[str],
    wavelengths_um: Collection[float],
    dataset_path: str | None = None,
) -> None:
    if dataset_path is None:
        dataset_path = os.path.join(dataset_config.output_dir, DATASET_FILENAME)
    with h5py.File(dataset_path, "a") as f:
        create_dataset_file_if_missing(
            f, wavelengths_um, dataset_config, materials_to_indices
        )
    if dataset_type == DatasetType.TRAIN:
        num_structures = dataset_config.num_training_structures
    elif dataset_type == DatasetType.VALIDATION:
        num_structures = dataset_config.num_validation_structures
    else:
        raise ValueError(f"Dataset type: {dataset_type} not supported")

    similarity_filter = None
    if dataset_config.closest_neighbor_threshold is not None:
        similarity_filter = SpectrumSimilarityFilter(
            faiss.IndexFlatIP(len(wavelengths_um) * 3),
            dataset_config.closest_neighbor_threshold,
            dataset_config.max_num_neighbors_above_threshold,
        )

    print(f"Generating {num_structures} rows for the {dataset_type.name} dataset")
    finite_aliases = [alias for alias in available_materials_aliases if alias != "Air"]
    structure_counts_by_num_layers = Counter(
        np.random.randint(
            dataset_config.num_layers_lo,
            dataset_config.num_layers_hi + 1,
            num_structures,
        )
    )
    for num_layers, num_structures in sorted(structure_counts_by_num_layers.items()):
        print(f"---> Generating {num_structures} structures with {num_layers} layers")
        num_chunks = int(np.ceil(num_structures / dataset_config.max_chunk_size))
        start = time.perf_counter()
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * dataset_config.max_chunk_size
            chunk_end = min(
                (chunk_idx + 1) * dataset_config.max_chunk_size, num_structures
            )
            chunk_length = chunk_end - chunk_start

            accumulated_structures_materials = []
            accumulated_structures_thicknesses = []
            accumulated_RTA = []
            rejected_batches = 0
            while chunk_length > 0:
                print(
                    f"-> Chunk {chunk_idx + 1}/{num_chunks}. Remaining structures: {chunk_length}"
                )
                num_materials = np.random.randint(
                    dataset_config.num_materials_lo,
                    dataset_config.num_materials_hi + 1,
                    chunk_length,
                )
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
                                np.random.choice(
                                    finite_aliases
                                    if num_materials_example == 1
                                    else available_materials_aliases,
                                    num_materials_example,
                                    replace=False,
                                ),
                                num_layers,
                            )
                            for num_materials_example in num_materials
                        ]
                    )
                )
                inf_layer_aliases = np.random.choice(
                    list(available_materials_aliases),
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

                if similarity_filter is not None:
                    valid_mask = similarity_filter.accept(RTA)
                    chunk_length -= valid_mask.sum()

                    if valid_mask.any():
                        rejected_batches = 0
                        accumulated_structures_materials.append(
                            structures_materials[valid_mask]
                        )
                        accumulated_structures_thicknesses.append(
                            structures_thicknesses[valid_mask]
                        )
                        accumulated_RTA.append(RTA[valid_mask])
                    else:
                        rejected_batches += 1
                        if rejected_batches >= MAX_CONSECUTIVE_REJECTED_BATCHES:
                            raise RuntimeError(
                                f"No spectra accepted in {rejected_batches} consecutive "
                                f"batches for {dataset_type.name}, {num_layers} layers. "
                                "Increase closest_neighbor_threshold or "
                                "max_num_neighbors_above_threshold, or disable the "
                                "similarity filter by setting closest_neighbor_threshold to null."
                            )
                else:
                    accumulated_structures_materials.append(structures_materials)
                    accumulated_structures_thicknesses.append(structures_thicknesses)
                    accumulated_RTA.append(RTA)
                    break

            structures_materials = np.vstack(accumulated_structures_materials)
            structures_thicknesses = np.vstack(accumulated_structures_thicknesses)
            RTA = np.vstack(accumulated_RTA)

            with h5py.File(dataset_path, "a") as f:
                write_data(
                    f,
                    num_layers,
                    chunk_idx,
                    len(wavelengths_um),
                    dataset_type,
                    structures_materials,
                    structures_thicknesses,
                    RTA,
                )
        print(
            f"=== Generated {num_structures} structures with {num_layers} layers in {int(time.perf_counter() - start)}s ==="
        )


def create_dataset_file_if_missing(
    file: h5py.File,
    wavelengths_um: List[float],
    config: DatasetConfiguration,
    materials_to_indices: Dict[str, int],
) -> None:
    if file.attrs.get("initialized", False):
        return
    file.attrs["wavelengths_um"] = wavelengths_um
    file.attrs["materials_to_indices"] = json.dumps(materials_to_indices)
    file.attrs["indices_to_materials"] = json.dumps(
        {v: k for k, v in materials_to_indices.items()}
    )
    file.attrs["dataset_type_to_index"] = json.dumps(
        {it.name: it.value for it in DatasetType}
    )
    file.attrs["max_layers"] = config.num_layers_hi
    file.attrs["num_rows"] = 0
    for dataset_type in DatasetType:
        file.create_group(dataset_type.name)
        file[dataset_type.name].attrs["num_rows"] = 0

    num_rows = config.num_training_structures + config.num_validation_structures
    print(f"Rows to generate: {num_rows}")
    file.attrs["initialized"] = True


def write_data(
    file: h5py.File,
    num_layers: int,
    chunk_idx: int,
    num_wavelengths: int,
    dataset_type: DatasetType,
    structures_materials: NDArray[int],
    structures_thicknesses: NDArray[float],
    RTA: NDArray[float],
) -> None:
    assert (
        structures_thicknesses.shape[0] == structures_materials.shape[0] == RTA.shape[0]
    ), (
        f"# structures_thicknesses rows: {structures_thicknesses.shape[0]}, "
        f"# structures_refractive_indices rows: {structures_materials.shape[0]}, "
        f"# RTA rows: {RTA.shape[0]}"
    )
    num_rows, num_cols = structures_materials.shape
    num_materials = num_cols - 2

    num_materials_group_key = f"num_layers={num_materials}"
    if num_materials_group_key not in file[dataset_type.name]:
        num_materials_group = file[dataset_type.name].create_group(
            num_materials_group_key
        )
    else:
        num_materials_group = file[dataset_type.name][num_materials_group_key]
    chunk_group = num_materials_group.create_group(f"chunk_idx={chunk_idx}")

    chunk_group.create_dataset(
        "structures_materials",
        (num_rows, num_cols),
        dtype="int32",
        maxshape=(num_rows, num_cols),
    )
    chunk_group.create_dataset(
        "structures_thicknesses",
        (num_rows, num_cols),
        dtype="float32",
        maxshape=(num_rows, num_cols),
    )
    chunk_group.create_dataset(
        "num_layers",
        (num_rows,),
        dtype="int32",
        maxshape=(num_rows,),
    )
    chunk_group.create_dataset(
        "RTA",
        (num_rows, num_wavelengths, 3),
        dtype="float32",
        maxshape=(num_rows, num_wavelengths, 3),
    )
    chunk_group.create_dataset(
        "dataset_type",
        (num_rows,),
        dtype="int8",
        maxshape=(num_rows,),
    )

    chunk_group["structures_materials"][:] = structures_materials
    chunk_group["structures_thicknesses"][:] = structures_thicknesses
    chunk_group["num_layers"][:] = num_layers
    chunk_group["RTA"][:] = RTA
    chunk_group["dataset_type"][:] = dataset_type.value

    chunk_group.attrs["num_rows"] = num_rows
    file[dataset_type.name].attrs["num_rows"] += num_rows
    file.attrs["num_rows"] += num_rows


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
        dataset_config = DatasetConfiguration(**json.load(f))
    dataset_path = prepare_output_dataset_path(dataset_config.output_dir)

    if dataset_config.random_seed is not None:
        print(f"Seeding np.random with {dataset_config.random_seed}")
        np.random.seed(dataset_config.random_seed)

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
    with atomic_output_path(dataset_path, overwrite=False) as temporary_path:
        for split in (DatasetType.TRAIN, DatasetType.VALIDATION):
            generate_dataset(
                split,
                dataset_config,
                available_materials_configurations_by_alias,
                materials_to_indices,
                available_materials_aliases,
                wavelengths_um,
                dataset_path=temporary_path,
            )


if __name__ == "__main__":
    main()
