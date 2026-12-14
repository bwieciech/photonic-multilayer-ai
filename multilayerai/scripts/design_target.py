"""Design a multilayer stack for a user-supplied normal-incidence R/T/A spectrum."""

import argparse
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.checkpoint_evaluation import (
    build_model_from_checkpoint,
    load_run_configuration,
)
from multilayerai.evaluation.thickness_polishing import (
    polish_thicknesses,
    simulate_stack,
)
from multilayerai.tmm_vectorized.differentiable_tmm import build_layer_index_tensor
from multilayerai.training.per_target.candidates import (
    VerifiedStructure,
    evaluate_decoded_candidates,
)
from multilayerai.training.per_target.configuration import resolve_device
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser


def read_target_csv(path: Path, wavelengths_um: NDArray) -> NDArray:
    frame = pd.read_csv(path)
    if frame.columns.tolist() != ["wavelength_um", "R", "T", "A"]:
        raise ValueError("Expected CSV columns wavelength_um,R,T,A in that order.")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("The target contains non-finite values.")
    if len(frame) != len(wavelengths_um) or not np.allclose(
        values[:, 0], wavelengths_um, rtol=1e-7, atol=1e-8
    ):
        raise ValueError(
            "CSV wavelengths must match the dataset wavelength grid in order."
        )
    rta = values[:, 1:]
    if (
        np.any(rta < -1e-6)
        or np.any(rta > 1 + 1e-6)
        or not np.allclose(rta.sum(axis=1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError(
            "R, T and A must be fractions in [0, 1] summing to one per wavelength."
        )
    return rta


def _score_candidate(
    candidate: VerifiedStructure,
    indices: Mapping[str, Callable[[float], complex]],
    target: torch.Tensor,
    wavelengths: torch.Tensor,
    config: TransformerInverseDesignerTrainingConfiguration,
    polish_steps: int,
    polish_lr: float,
) -> dict:
    aliases = candidate.structure_materials
    thicknesses = candidate.structure_thicknesses_um
    spectrum = candidate.training_grid_rta
    mae = candidate.training_grid_l1
    if polish_steps and thicknesses:
        functions = np.array([[indices[alias] for alias in aliases]], dtype=object)
        index_tensor = build_layer_index_tensor(
            functions, wavelengths.cpu().numpy(), wavelengths.device
        )[0].T
        refined = polish_thicknesses(
            index_tensor,
            np.asarray(thicknesses),
            target,
            wavelengths,
            config.t_min_um,
            config.t_max_um,
            polish_steps,
            polish_lr,
        )
        refined_spectrum = simulate_stack(
            index_tensor,
            wavelengths.new_tensor(refined.thicknesses_um),
            wavelengths,
            len(wavelengths),
        )
        refined_mae = (refined_spectrum - target).abs().mean().item()
        if refined_mae < mae:
            thicknesses = refined.thicknesses_um
            spectrum = refined_spectrum.detach().cpu().numpy()
            mae = refined_mae
    return {
        "raw_mae": candidate.training_grid_l1,
        "mae": mae,
        "incident_medium": aliases[0],
        "layers": [
            {"material": alias, "thickness_um": thickness}
            for alias, thickness in zip(aliases[1:-1], thicknesses, strict=True)
        ],
        "substrate": aliases[-1],
        "simulated_rta": spectrum.tolist(),
    }


def design_target(
    run_dir: Path,
    dataset_path: Path,
    refractive_indices_dir: Path,
    target_csv: Path,
    checkpoint_filename: str = "best_checkpoint.pth",
    decode: str = "greedy",
    num_samples: int = 1,
    seed: int = 0,
    polish_steps: int = 0,
    polish_lr: float = 0.02,
    device: str = "auto",
) -> dict:
    if decode not in {"greedy", "stochastic"}:
        raise ValueError("decode must be greedy or stochastic.")
    if num_samples < 1 or (decode == "greedy" and num_samples != 1):
        raise ValueError(
            "Use a positive sample count and exactly one sample for greedy decoding."
        )
    if polish_steps < 0 or not math.isfinite(polish_lr) or polish_lr <= 0:
        raise ValueError(
            "Polish steps must be nonnegative and the learning rate finite and positive."
        )
    device = resolve_device(device)
    config = load_run_configuration(str(run_dir), checkpoint_filename)
    checkpoint_path = run_dir / checkpoint_filename
    with RTADataset(
        str(dataset_path),
        cache_data=False,
        dataset_type=DatasetType.TRAIN,
        mode=RTADatasetMode.TARGETS,
    ) as dataset:
        target = read_target_csv(target_csv, dataset.wavelengths_um)
        target_dataset = SingleTargetDataset(dataset, target, number_of_rows=1)
        model = build_model_from_checkpoint(
            config, dataset, str(checkpoint_path), torch.device(device)
        )

    indices = RefractiveIndexInfoCsvParser.build_refractive_index_map(
        str(refractive_indices_dir)
    )
    indices["Air"] = lambda wavelength_um: 1.00027
    missing = sorted(set(target_dataset.materials_to_indices) - set(indices))
    if missing:
        raise ValueError(f"Missing refractive indices for materials {missing}.")

    torch.manual_seed(seed)
    target_tensor = torch.as_tensor(target, dtype=torch.float64, device=device)
    with torch.no_grad():
        decoded = model.decode(
            target_tensor.float().unsqueeze(0),
            greedy=decode == "greedy",
            max_steps=config.max_seq_len,
            num_samples=num_samples,
        )
        evaluation = evaluate_decoded_candidates(
            decoded,
            target,
            target_dataset,
            config,
            indices,
            device,
        )
    if not evaluation.structures:
        raise ValueError(
            f"No complete candidate with a finite simulated spectrum among {num_samples} draws."
        )

    wavelengths = torch.as_tensor(
        target_dataset.wavelengths_um, dtype=torch.float64, device=device
    )
    best = min(
        (
            _score_candidate(
                candidate,
                indices,
                target_tensor,
                wavelengths,
                config,
                polish_steps,
                polish_lr,
            )
            for candidate in evaluation.structures
        ),
        key=lambda result: result["mae"],
    )
    return {
        "checkpoint": str(checkpoint_path),
        "seed": seed,
        "decode": decode,
        "kv_cache": model.uses_kv_cache(),
        "num_samples": num_samples,
        "valid_candidates": evaluation.number_of_valid_structures,
        "polish_steps": polish_steps,
        "polish_lr": polish_lr,
        "wavelengths_um": target_dataset.wavelengths_um.tolist(),
        "channels": ["R", "T", "A"],
        **best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="trained checkpoint directory"
    )
    parser.add_argument("--checkpoint-filename", default="best_checkpoint.pth")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        required=True,
        help="HDF5 dataset with the checkpoint's material vocabulary and wavelength grid",
    )
    parser.add_argument(
        "--refractive-indices-dir",
        type=Path,
        required=True,
        help="directory of optical-constant CSVs",
    )
    parser.add_argument(
        "--target-csv",
        type=Path,
        required=True,
        help="CSV with header wavelength_um,R,T,A on the checkpoint grid",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="destination JSON for the best stack and simulated spectrum",
    )
    parser.add_argument("--decode", choices=["greedy", "stochastic"], default="greedy")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="candidate count for stochastic decoding",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--polish-steps",
        type=int,
        default=0,
        help="bounded thickness-refinement steps per candidate",
    )
    parser.add_argument("--polish-lr", type=float, default=0.02)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    try:
        result = design_target(**arguments)
        serialized = json.dumps(result, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(
        f"Best MAE {result['mae']:.6g} from {result['valid_candidates']} valid candidates. Wrote {output}"
    )


if __name__ == "__main__":
    main()
