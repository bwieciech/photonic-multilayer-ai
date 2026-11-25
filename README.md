# Photonic Multilayer AI

[![Tests](https://github.com/bwieciech/photonic-multilayer-ai/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/bwieciech/photonic-multilayer-ai/actions/workflows/tests.yml)

Given a target reflectance, transmittance, and absorptance (R/T/A) spectrum, the inverse designer proposes a sequence of
materials and layer thicknesses. A transfer-matrix method (TMM) computes the spectrum of each proposed stack.
Researchers can train a transformer on simulated structures, fine-tune it with simulator feedback, and evaluate new
designs against their target spectra. A separate forward model learns to predict spectra directly from structures.

## Run a first experiment

From a checkout, create a Python 3.12 environment and install the package. The dependencies are listed in
[pyproject.toml](pyproject.toml). PyTorch uses CUDA for training when available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
multilayer-download-indices --output-dir data/refractive_indices
multilayer-generate-static --config-path configs/datasets/static.json
multilayer-train --config-path configs/runs/sft.json
```

The static configuration generates 1,048,576 training stacks and 262,144 validation stacks with 2–20 finite layers. It
simulates each stack at normal incidence on a 111-point grid from 3 to 14 µm. The supervised fine-tuning (SFT) example
trains for one epoch.
Set `cache_data` to `false` in the training configuration to read samples from disk when the full dataset exceeds
available memory. Paths in configuration files are relative to the working directory. The examples write datasets under
`data/` and training runs under `runs/`.

Within each split, the generator compares each candidate to the spectra accepted so far, including those in the same
batch. The default allows up to five neighbors with cosine similarity strictly above 0.995. Set
`max_num_neighbors_above_threshold` to `0` to reject the first such match, or set `closest_neighbor_threshold` to `null`
to disable filtering.

The inverse designer and forward predictor default to GELU. Set the top-level `activation` field in the run JSON to
`gelu`, `relu`, `sigmoid`, or `tanh`.

The trainer prints the run directory under `runs/sft/` and saves the configuration, metrics, and checkpoints there.
Replace `<run-id>` with the directory name printed by the trainer to evaluate the checkpoint on the validation split.

```bash
RUN_DIR="runs/sft/<run-id>"
multilayer-evaluate --run-dir "$RUN_DIR" --dataset-path data/static/dataset.hdf5 \
    --checkpoint-filename checkpoint.pth --output runs/evaluation.json
```

The JSON records the decoding mode, reward, and diagnostics. For comparisons across training objectives, checkpoint
evaluation uses the vectorized TMM and unshaped L1 reward with the recorded invalid and unfinished penalties. The report
identifies both the training and evaluation settings. Use `--decode stochastic --seed 42` to evaluate sampled designs.

For SFT validation, loss and accuracy are averaged over valid tokens. When invalid or unfinished designs carry
penalties, each evaluated design contributes once to the checkpoint-selection reward. The separate `spectrum_l1_mean`
measures only finite simulated spectra.

## Design a stack for your own spectrum

Supply a CSV with header `wavelength_um,R,T,A` and one row per wavelength on the checkpoint's training grid, in the same
order. Enter R, T, and A as fractions that sum to one at each wavelength. For example, a row reading
`3.0,0.35,0.55,0.10` requests 35% reflectance at 3 µm.

```bash
multilayer-design --run-dir "$RUN_DIR" --dataset-path data/static/dataset.hdf5 \
    --refractive-indices-dir data/refractive_indices --target-csv target.csv \
    --decode stochastic --num-samples 16 --seed 42 --polish-steps 20 \
    --output runs/design.json
```

The model proposes 16 candidates. Each complete candidate is simulated, and optional thickness refinement uses gradients
through the TMM while holding the material sequence fixed. The JSON reports the winning stack, its simulated spectrum,
and the mean absolute error over all wavelengths and channels. The command reports a failure if no candidate yields a
complete, finite design.

## Train with simulator feedback

PPO, GRPO, and DPO can use the spectra in `data/static/dataset.hdf5` directly. To include synthetic targets, generate
a target-only HDF5 dataset using the static dataset's material vocabulary and wavelength grid. The
[target configuration](configs/datasets/targets.json) produces 1,048,576 training spectra and 262,144 validation spectra.
In each split, 25% are synthetic notches (F4a), 25% are two-band profiles (F4b), and 50% are retained from the
corresponding static split. The optional F1 family samples absorptance between 0.05 and 0.95 in each of its three bands
by default.

```bash
multilayer-generate-targets --config-path configs/datasets/targets.json
```

### Fine-tune the SFT checkpoint with GRPO

1. Copy the SFT configuration so the model dimensions and thickness bounds match the checkpoint.

   ```bash
   cp configs/runs/sft.json runs/grpo.json
   ```

2. Open `runs/grpo.json` in your editor and set or add the fields below. Replace `<run-id>` with the name of the
   SFT directory containing `checkpoint.pth`. To use only simulated targets, set `dataset_path` to
   `"data/static/dataset.hdf5"`.

   | Field                 | JSON value                    |
   |-----------------------|-------------------------------|
   | `training_method`     | `"grpo"`                      |
   | `dataset_path`        | `"data/targets/dataset.hdf5"` |
   | `load_checkpoint_dir` | `"runs/sft/<run-id>"`         |
   | `output_path`         | `"runs/grpo"`                 |
   | `grpo_group_size`     | `4`                           |
   | `learning_rate`       | `0.0001`                      |

3. Save the file and start training.

   ```bash
   multilayer-train --config-path runs/grpo.json
   ```

GRPO's `grpo_group_size` and DPO's `dpo_num_candidates` control how many proposals are scored per target.
The `reward_mode` field accepts `l1`, `shape_aware`, or `band_contrast`. Use
`resume_checkpoint_dir` to resume the same training method with optimizer state. Use `load_checkpoint_dir` for a fresh
optimizer and a new objective. The [training configuration](multilayerai/configuration/transformer_inverse_designer_training_configuration.py)
defines the available settings, defaults, and constraints.

## Other experiments

| Task                                  | Entry point                                                                                                                                     |
|---------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| Train the forward spectrum predictor  | `multilayer-train-predictor --config-path configs/runs/forward.json`                                                                            |
| Fine-tune a checkpoint for one target | `multilayer-finetune --run-dir "$RUN_DIR" --dataset-path data/targets/dataset.hdf5 --target-index 0 --method grpo --output-dir runs/specialist` |
| Subsample a target dataset            | `python -m multilayerai.scripts.subsample_target_dataset --help`                                                                                |
| Evaluate a collection of checkpoints  | `python -m multilayerai.scripts.evaluate_experiment_checkpoints --help`                                                                         |
| Inspect training progress             | `python -m multilayerai.scripts.monitor_training_runs --help`                                                                                   |

Batch checkpoint evaluation writes one JSON result per experiment. Use `--skip-existing` to evaluate only experiments
without a result file in the output directory.

For single-target fine-tuning, `--target-split` and `--target-index` select the spectrum from the dataset.
The forward predictor ignores padding when pooling layer representations.

For Python experiments, [unpolarized_RT_vec](multilayerai/tmm_vectorized/tmm_vectorized.py) accepts stacks, wavelengths
in µm, and angles of incidence in radians. The [differentiable TMM](multilayerai/tmm_vectorized/differentiable_tmm.py)
supports gradients through thickness at normal incidence. [polish_thicknesses](multilayerai/evaluation/thickness_polishing.py)
refines a fixed material sequence against a supplied R/T/A spectrum.

## Data and provenance

The downloader retrieves 16 refractive-index datasets and verifies each CSV against its pinned SHA-256 digest.
Filenames identify the material and measurement source. The static generator assigns material indices in sorted
filename order, using the alias before the first underscore. For your own CSVs, use the `wl,n` and optional `wl,k`
format, with wavelengths in µm spanning the simulation grid. Use the same material indices and wavelength grid for a
checkpoint and its evaluation dataset.

Cite M. N. Polyanskiy, *Refractiveindex.info database of optical constants*, Scientific Data 11, 94 (2024), and the
papers reporting the measurements for the materials you use. Each download entry identifies the corresponding database
record. [Database and citation guidance](https://github.com/polyanskiy/refractiveindex.info-database) · [Data descriptor](https://doi.org/10.1038/s41597-023-02898-2) · [Download sources](multilayerai/scripts/download_refractive_indices.py)

The vectorized solver builds on Steven Byrnes' transfer-matrix implementation. [tmm](https://github.com/sbyrnes321/tmm) ·
[Thin-film optics derivation](https://arxiv.org/abs/1603.02720)

## Development

Install in editable mode and run the tests offline. The suite uses synthetic optical constants and a small HDF5 fixture
containing simulated structures and spectra.

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover
```

Build the source distribution and wheel locally with these commands.

```bash
python -m pip install build
python -m build
```

The software is distributed under the [MIT license](LICENSE). The upstream TMM attribution is included in
[licenses/tmm.txt](licenses/tmm.txt).
