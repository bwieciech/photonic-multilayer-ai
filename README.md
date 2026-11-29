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

The static configuration requests 1,048,576 training stacks, 262,144 validation stacks, and 262,144 test stacks with
2–20 finite layers. It simulates each stack at normal incidence on a 111-point grid from 3 to 14 µm. The supervised
fine-tuning (SFT) example trains for one epoch.
Set `cache_data` to `false` in the training configuration to read samples from disk when the full dataset exceeds
available memory. Paths in configuration files are relative to the working directory. The examples write datasets under
`data/` and training runs under `runs/`.

The generator compares each candidate's flattened R/T/A spectrum with every previously accepted spectrum, across
all layer counts and splits, including earlier acceptances in the current batch. It rejects a candidate when its
closest neighbor has cosine similarity strictly above `closest_neighbor_threshold` (default `0.995`). Equality passes.
Set the threshold to `null` to disable filtering. Remove the retired `max_num_neighbors_above_threshold` field from
older generation configs. A strict threshold can exhaust the distinct spectra available for a requested quota.
While filtering, the generator retains the original float32 spectra in a temporary file to resolve comparisons
close to the cutoff. Allow 12 bytes per wavelength per accepted row in temporary disk space, in addition to the
in-memory nearest-neighbor index. At 111 wavelengths and 1,572,864 accepted rows this is about 1.95 GiB of temporary
disk space.

`num_test_structures` sets the TEST size and defaults to zero for older configs. Each split draws its layer-count
histogram uniformly over the configured range. For exact counts, set `layer_counts_by_split`, for example
`{"TEST": {"2": 16, "3": 16}}` when `num_test_structures` is 32. Split labels are shuffled without replacement within
each layer count. The HDF5 file records the realized quotas, seed, threshold, and dataset ID. Generate a fresh static file
and rebuild derived targets to obtain a new holdout. Existing two-split HDF5 files remain readable.

The inverse designer and forward predictor use a standard Transformer by default. Set `"is_fanformer": true` in
either training JSON to use FANFormer. Each attention block maps its input to cosine, sine, and affine features
before projecting queries, keys, and values. The inverse designer applies the same map to its decoder queries
and spectral context in cross-attention. FANFormer uses pre-layer normalization and SwiGLU in every block.
Each SwiGLU branch uses the configured feed-forward hidden width. [FANFormer architecture, Section 3](https://arxiv.org/pdf/2502.21309#page=4)

The default `fan_p_ratio` is 0.25. For an embedding of width 128, this gives 32 cosine, 32 sine, and 64 affine
features. A custom ratio can be at most 0.5 and must allocate at least one feature per trigonometric branch
after rounding down.

Both models default to `"position_embedding_type": "rope"` in the training JSON. RoPE rotates adjacent pairs
of query and key channels in each attention head. An odd-width head passes its last channel through.
The inverse decoder's cross-attention indexes queries by layer-sequence position and keys by wavelength-bin
position, each starting at zero. [RoFormer, Section 3.2](https://arxiv.org/pdf/2104.09864#page=5)

Both models also accept `"learned_absolute"` and `"sinusoidal"`. The former learns a vector for each position,
and the latter adds fixed sine and cosine vectors. The inverse designer indexes wavelength bins and decoder
steps separately. Parallel forward predictors learn separate tables in learned mode and share the fixed
sinusoidal table. Resuming with the field omitted uses the checkpoint's saved encoding.

The inverse decoder normalizes layer thickness in µm to the interval from 0 to 1 using `t_min_um` and `t_max_um`.
It retains the normalized thickness and adds one sine/cosine pair per frequency. Set `num_thickness_frequencies` in
the inverse training JSON to choose the number of frequencies (1 to 126). The default of 8 gives 17 features,
with frequencies doubling from 1 to 128 cycles across the thickness range. Each material learns a scale for each
thickness feature. The decoder concatenates the material embedding, role embedding, and scaled Fourier features in
that order. For embedding width `D` and `K` frequencies, a linear layer maps the resulting `2 * D + 2 * K + 1`
channels to `D`, followed by the configured activation and position encoding.

The incident Air, a later Air substrate, and sequence markers use only their material and role embeddings.
Non-Air tokens use the layer embedding while decoding. EOS marks the preceding material as the substrate.

The `activation` setting controls the token projection in the inverse designer.
It also controls the task output heads in both models and the standard Transformer's feed-forward blocks.
It defaults to `gelu` and also accepts `relu`, `sigmoid`, or `tanh`.

Both trainers evaluate VALIDATION after each epoch. The inverse trainer selects the greatest validation reward.
The forward trainer selects the lowest validation MSE for each model depth. `checkpoint.pth` holds resumable training
state and `best_checkpoint.pth` contains the selected weights. At the epoch limit or after forward early stopping,
the trainer evaluates the full nonempty TEST split and writes `test_metrics.json` when validation has selected
available weights with a finite score. The inverse trainer's
`max_eval_batches` cap applies to routine validation. Training on a legacy dataset without TEST skips final evaluation.

For hyperparameter sweeps or intermediate training stages, set `evaluate_test_on_finish` to `false`. Select the run
using VALIDATION. To run the trainer's final TEST protocol later, resume the selected run with
`evaluate_test_on_finish` set to `true` and the same epoch limit. To evaluate an inverse model with the common L1
checkpoint evaluator, replace `<run-id>` below with the run directory.

```bash
RUN_DIR="runs/sft/<run-id>"
multilayer-evaluate --run-dir "$RUN_DIR" --dataset-path data/static/dataset.hdf5 \
    --split TEST --checkpoint-filename best_checkpoint.pth --output runs/evaluation.json
```

The JSON records the decoding mode, reward, and diagnostics. For comparisons across training objectives, checkpoint
evaluation uses the vectorized TMM and unshaped L1 reward with the recorded invalid and unfinished penalties. The report
identifies both the training and evaluation settings. Use `--decode stochastic --seed 42` to evaluate sampled designs.

For SFT validation, loss and accuracy are averaged over valid tokens. When invalid or unfinished designs carry
penalties, each evaluated design contributes once to the checkpoint-selection reward. The separate `spectrum_l1_mean`
measures only finite simulated spectra.

### Choose materials for coatings and substrates

Edit `thin_film_materials` and `substrate_materials` in [static.json](configs/datasets/static.json)
to choose what the generator samples. Edit the same fields in [sft.json](configs/runs/sft.json) to
choose which structures the inverse designer can propose. The two files are independent. For example,
you can generate spectra on seven substrates and train a designer to reproduce those spectra on Si alone.
Supervised training requires the labeled layers and substrates to be allowed by the model. PPO, GRPO, and
DPO use target spectra and can search a different set of structures.

Use exact material aliases from the downloaded filenames. The examples allow 15 deposited films and seven
physical substrates. `LZOS%20K108` is the alias for K108 glass, which is included as a substrate.
Add `Al` to the substrate list for aluminum mirror bodies, or `Air` for a free-standing stack.
The incident medium is always Air. A material can appear in both lists. When specifying a film list,
set `num_materials_lo` and `num_materials_hi` within its size. The dataset keeps IDs for all available
materials, including those outside both lists.
Each alias still selects one refractive-index table in either role. For example, a sapphire substrate and
a sputtered alumina film can use separate aliases and CSVs when their optical constants differ.

For a new dataset or model, omitting a field or setting it to `null` allows every eligible material in
that role. An empty list is an error. Evaluation, per-target fine-tuning, and resume use the checkpoint's
model lists. A weights-only training run using `load_checkpoint_dir` can replace either saved list by
supplying a new list for that role.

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
[target configuration](configs/datasets/targets.json) requests 1,048,576 training spectra, 262,144 validation spectra,
and 262,144 test spectra. In each split, 25% are synthetic notches (F4a), 25% are two-band profiles (F4b), and 50% are
retained from the corresponding static split. The optional F1 family samples absorptance between 0.05 and 0.95 in each
of its three bands by default.

Set target counts independently under `family_counts.TRAIN`, `family_counts.VALIDATION`, and `family_counts.TEST`.
Retention rows record their original row index and come from the corresponding static split. Hard/smooth variants of
a synthetic target belong to the same split. The shipped target recipe sets `closest_neighbor_threshold` to `null` to
preserve its paired profiles. To enforce spectral separation across all target rows too, set a numeric threshold.
Both members of a proposed pair must satisfy it against each other and previously accepted rows.
Target subsampling retains the entire available TEST split by default. Use `--test-rows` to select a different count.

When an inverse checkpoint was initialized from another dataset, its final TEST report includes an overlap audit
against upstream TRAIN and VALIDATION rows. The audit uses the TEST dataset's threshold, falling back to the upstream
dataset's threshold. Inspect `upstream_overlap` for matching TEST rows, unavailable source files, changed dataset IDs,
or an unspecified threshold before interpreting the result.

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
