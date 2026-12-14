# Photonic Multilayer AI

[![Tests][badge]][workflow]

[badge]: https://github.com/bwieciech/photonic-multilayer-ai/actions/workflows/tests.yml/badge.svg?branch=master
[workflow]: https://github.com/bwieciech/photonic-multilayer-ai/actions/workflows/tests.yml

Given a target reflectance, transmittance, and absorptance (R/T/A) spectrum, the inverse designer proposes a sequence of
materials and layer thicknesses. A transfer-matrix method (TMM) computes the spectrum of each proposed stack.
Researchers can train a transformer on simulated structures, fine-tune it with simulator feedback, and evaluate new
designs against their target spectra.

## Run a first experiment

### Install the package

From the repository root, create a virtual environment and install the package. The dependencies are listed in
[pyproject.toml](pyproject.toml).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Paths in configuration files are relative to the working directory. The examples write datasets under `data/` and
training runs under `runs/`.

### Generate the static dataset

The default static configuration simulates stacks with 2–20 finite layers at normal incidence on a 111-point wavelength
grid from 3 to 14 µm. Download the refractive-index data, then generate the dataset.

```bash
multilayer-download-indices --output-dir data/refractive_indices
multilayer-generate-static --config-path configs/datasets/static.json
```

#### Spectrum filtering and layer counts

The generator compares each candidate's flattened R/T/A spectrum with every previously accepted spectrum, across
all layer counts and splits, including earlier acceptances in the current batch. It rejects a candidate when the mean
absolute difference from its closest neighbor, taken over all wavelengths and channels, is strictly below
`min_mean_absolute_difference` (default `0.05`). Equality passes. With the default, any two accepted spectra differ by
at least five percentage points on average.
Set the threshold to `null` to disable filtering. A large threshold can exhaust the distinct spectra available for a
requested quota. The generator then keeps sampling without a limit, because `max_consecutive_rejected_batches` defaults
to `null`; its progress output shows how many spectra each layer count has accepted. To make generation fail instead,
set the key to the number of consecutive batches that may add no spectrum for a layer count.

The static configuration sets exact quotas for each finite-layer count in `layer_counts_by_split`. The quotas for
`TRAIN`, `VALIDATION`, and `TEST` must sum to `num_training_structures`, `num_validation_structures`, and
`num_test_structures`, respectively. If you omit a split from the mapping, the generator samples its layer counts
uniformly over the configured range. Split labels are shuffled without replacement within each layer count.
The HDF5 file records the realized quotas, seed, threshold, and dataset ID. To create a different holdout, change
`random_seed`, generate a new static file, and rebuild its derived targets.

#### Choose materials for coatings and substrates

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

### Train the inverse designer

The supervised fine-tuning (SFT) example trains for one epoch. For a full experiment, adjust `num_epochs` in
[sft.json](configs/runs/sft.json). Set `cache_data` to `false` in the same file to read samples from disk when the
dataset exceeds available memory. PyTorch uses CUDA for training when available.

```bash
multilayer-train --config-path configs/runs/sft.json
```

#### Inverse designer KV cache

The inverse designer uses a key/value (KV) cache by default. Set `"kv_cache": true` or `"kv_cache": false` in
[sft.json](configs/runs/sft.json), or pass `kv_cache=True` or `kv_cache=False` to `TransformerInverseDesigner`.

With caching enabled, each decoder block shares spectrum projections across candidates for the same target.
It keeps separate self-attention keys and values for each candidate and processes one new layer position at a time.
With caching disabled, the model recomputes the spectrum and every prefix position for each prediction.
This slower setting is useful for checking the cache.

Both settings use the same per-position operations so changing the switch preserves seeded results under deterministic
execution with the same weights, inputs, batch layout, device and precision. The same rule applies to SFT when it feeds
predicted thicknesses back for materials allowed as both films and substrates. The loss calculation still uses a
full forward pass with gradients.

Resume uses the saved setting. A weights-only run with `load_checkpoint_dir` uses the new run's setting.
Evaluation and single-target design read `configuration.json` when present and otherwise use the checkpoint settings.
Per-target fine-tuning uses the configuration stored in the source checkpoint. Attention interventions, forward hooks
and custom model `forward` overrides use the ordinary full-prefix path with either setting. Cache tensors live only
for the current decode or feedback pass and are never saved in checkpoints.

#### Attention and feed-forward blocks

The inverse designer and forward predictor use a standard Transformer by default. Set `"is_fanformer": true` in
either training JSON to use FANFormer. Each FANFormer attention block maps its inputs to cosine, sine, and affine
features before projecting queries, keys, and values. In the inverse designer, FANFormer cross-attention applies
the same map to the decoder queries and the spectral context.

The default `fan_p_ratio` is 0.25. For an embedding of width 128, this gives 32 cosine, 32 sine, and 64 affine
features. A custom ratio can be at most 0.5 and must allocate at least one feature per trigonometric branch
after rounding down.

FANFormer uses pre-layer normalization and SwiGLU feed-forward blocks. The gate activation is always SiLU.
The gate and value branches each have the configured feed-forward hidden width.
[FANFormer architecture, Section 3](https://arxiv.org/pdf/2502.21309#page=4)

In both architectures, `activation` sets the nonlinearity in the inverse designer's token projection and in both
models' output heads. The standard Transformer's feed-forward blocks also use this setting.
The choices are `gelu` (the default), `relu`, `sigmoid`, and `tanh`.

#### Position encoding

Both models default to `"position_embedding_type": "rope"` in the training JSON. RoPE rotates adjacent pairs
of query and key channels in each attention head. An odd-width head passes its last channel through.
The inverse decoder's cross-attention indexes queries by layer-sequence position and keys by wavelength-bin
position, each starting at zero. [RoFormer, Section 3.2](https://arxiv.org/pdf/2104.09864#page=5)

Both models also accept `"learned_absolute"` and `"sinusoidal"`. The former learns a vector for each position,
and the latter adds fixed sine and cosine vectors. The inverse designer indexes wavelength bins and decoder
steps separately. Parallel forward predictors learn separate tables in learned mode and share the fixed
sinusoidal table. Resuming with the field omitted uses the checkpoint's saved encoding.

#### Layer embeddings

The inverse decoder normalizes layer thickness in µm to the interval from 0 to 1 using `t_min_um` and `t_max_um`.
It retains the normalized thickness and adds one sine/cosine pair per frequency. Set `num_thickness_frequencies` in
the inverse training JSON to choose the number of frequencies (1 to 126). The default of 8 gives 17 features,
with frequencies doubling from 1 to 128 cycles across the thickness range. Each material learns a scale for each
thickness feature. The decoder concatenates the material embedding, role embedding, and scaled Fourier features in
that order. For embedding width `D` and `K` frequencies, a linear layer maps the resulting `2 * D + 2 * K + 1`
channels to `D`, followed by the configured activation and position encoding.

The incident Air, a later Air substrate, and sequence markers use only their material and role embeddings.
Non-Air tokens use the layer embedding while decoding. EOS marks the preceding material as the substrate.

### Evaluate a checkpoint

Both trainers evaluate VALIDATION after each epoch. The inverse trainer selects the greatest validation reward.
The forward trainer selects the lowest validation MSE for each model depth. `checkpoint.pth` holds resumable training
state and `best_checkpoint.pth` contains the selected weights. At the epoch limit or after forward early stopping,
the trainer evaluates the full nonempty TEST split and writes `test_metrics.json` when validation has selected
available weights with a finite score. The inverse trainer's `max_eval_batches` cap applies to routine validation.

In the forward training JSON, set `"early_stopping_min_delta": 0.001` to reset patience when any depth's
validation MSE drops by more than 0.001 from its own last reset value. Smaller gains accumulate and still
update the best weights. The default of `0.0` counts any decrease. Training stops when consecutive epochs
without a reset exceed `early_stopping_epochs_threshold` (default 3, so training stops on the fourth).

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
a target-only HDF5 dataset using the static dataset's material vocabulary and wavelength grid.

### Configure the target dataset

The default target configuration matches the static split sizes. In each split, 50% of the spectra come from the
corresponding static split (`retention`). The other 50% is divided almost equally among five synthetic types, about
10% each: `F3`, `F4a`, `F4b`, `F5`, and `F6`. To change the mix for an experiment, edit the row counts under
`family_counts.TRAIN`, `family_counts.VALIDATION`, and `family_counts.TEST` independently in
[targets.json](configs/datasets/targets.json). Use `0` for any target type you want to omit from a split.

| Configuration key | Target spectrum                                                                                          |
|-------------------|----------------------------------------------------------------------------------------------------------|
| `F0`              | TMM spectrum of a Ge/Ag/Ge/Ag coating on Si, with sampled film thicknesses.                              |
| `F1`              | Independent absorptance levels in the 3–5, 5–8, and 8–14 µm bands, sampled from 0.05 to 0.95 by default. |
| `F2`              | High absorptance in a radiative-cooling window (8–13 or 8–14 µm by default) and low absorptance outside. |
| `F3`              | One high-absorptance band on a low background, with a randomly sampled start wavelength and width.       |
| `F4a`             | A single low-absorptance notch in an otherwise high-absorptance spectrum.                                |
| `F4b`             | Two separate bands of high absorptance on a low-absorptance background.                                  |
| `F5`              | An absorbing transmission stopband. Outside the band, transmittance is high or equals reflectance.       |
| `F6`              | A narrow Gaussian absorptance peak with a sampled center, width, amplitude, and baseline.                |
| `F7`              | TMM spectrum of a Salisbury screen, multi-cavity stack, or Tamm structure with sampled layer parameters. |
| `retention`       | A spectrum copied from the matching static split, with its original row index recorded.                  |

The absorptance profiles (`F1` through `F4b`, plus `F6`) have zero transmittance, so reflectance is one minus
absorptance. When the generator produces hard-edged and smooth versions of a target, both belong to the same split.
The default recipe sets `min_mean_absolute_difference` to `null` to preserve these pairs. To enforce spectral separation
across all target rows too, set a numeric threshold.
Both members of a proposed pair must satisfy it against each other and previously accepted rows.
`max_consecutive_rejected_batches` also defaults to `null`, so generation keeps sampling without a limit. To make it
fail when a family runs out of distinct rows in a split, set the key to the number of consecutive batches that may add
no row.

`center_wavelength_holdout` keeps the synthetic targets of different splits apart by center wavelength. The center is
the band midpoint for `F3`, `F4a`, and `F5`, the midpoint between the start of the first band and the end of the second
for `F4b`, and the sampled center for `F6` and `F7`. VALIDATION and TEST accept only targets centered inside their
windows in `windows_um`. TRAIN accepts only targets centered at least `guard_um` outside every window, so the centers of
two synthetic targets from different splits differ by more than `guard_um`. Windows of different splits must be at
least `guard_um` apart. Each window removes its width plus twice the guard from the centers available to TRAIN. `F0`,
`F1`, and `F2` have no center wavelength, so each can have rows in only one split while the hold-out is set. Generation
fails at startup when a family cannot reach the region of a split that requests its rows. Retention rows are not
affected. Set the key to `null` to sample every split from the full parameter ranges.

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
optimizer and a new objective. The
[training configuration](multilayerai/configuration/transformer_inverse_designer_training_configuration.py)
defines the available settings, defaults, and constraints.

## Other experiments

Train the forward spectrum predictor

```bash
multilayer-train-predictor --config-path configs/runs/forward.json
```

Fine-tune a checkpoint for one target

```bash
multilayer-finetune --run-dir "$RUN_DIR" --dataset-path data/targets/dataset.hdf5 \
    --target-index 0 --method grpo --output-dir runs/specialist
```

For single-target fine-tuning, `--target-split` and `--target-index` select the spectrum from the dataset.
The forward predictor ignores padding when pooling layer representations.

For Python experiments, [unpolarized_RT_vec](multilayerai/tmm_vectorized/tmm_vectorized.py) accepts stacks, wavelengths
in µm, and angles of incidence in radians. The [differentiable TMM](multilayerai/tmm_vectorized/differentiable_tmm.py)
supports gradients through thickness at normal incidence.
[polish_thicknesses](multilayerai/evaluation/thickness_polishing.py)
refines a fixed material sequence against a supplied R/T/A spectrum.

## Data and provenance

The downloader retrieves the following 16 refractive-index datasets from Refractiveindex.info and verifies each CSV
against its pinned SHA-256 digest.

| Material                                   | Downloaded CSV             | Source record                          |
|--------------------------------------------|----------------------------|----------------------------------------|
| Silver                                     | `Ag_Yang.csv`              | [Yang et al. (2015)][ri-ag]            |
| Aluminum                                   | `Al_Rakic.csv`             | [Rakić (1995)][ri-al]                  |
| Aluminum oxide                             | `Al2O3_Kischkat.csv`       | [Kischkat et al. (2012)][ri-al2o3]     |
| Aluminum nitride                           | `AlN_Kischkat.csv`         | [Kischkat et al. (2012)][ri-aln]       |
| Evaporated gold                            | `Au_Olmon-ev.csv`          | [Olmon et al. (2012)][ri-au]           |
| Germanium                                  | `Ge_Burnett.csv`           | [Burnett et al. (2016)][ri-ge]         |
| Hafnium dioxide                            | `HfO2_Franta.csv`          | [Franta et al. (2015)][ri-hfo2]        |
| Magnesium fluoride                         | `MgF2_Franta.csv`          | [Franta et al. (2017)][ri-mgf2]        |
| Silicon                                    | `Si_Shkondin.csv`          | [Shkondin et al. (2017)][ri-si]        |
| Silicon nitride                            | `Si3N4_Kischkat.csv`       | [Kischkat et al. (2012)][ri-si3n4]     |
| Silicon dioxide                            | `SiO2_Kischkat.csv`        | [Kischkat et al. (2012)][ri-sio2]      |
| Tantalum pentoxide                         | `Ta2O5_Franta.csv`         | [Franta et al. (2015)][ri-ta2o5]       |
| Titanium nitride (atomic layer deposition) | `TiN_Beliaev-ALD.csv`      | [Beliaev et al. (2023)][ri-tin]        |
| Titanium dioxide                           | `TiO2_Kischkat.csv`        | [Kischkat et al. (2012)][ri-tio2]      |
| Zinc selenide                              | `ZnSe_Querry.csv`          | [Querry (1987)][ri-znse]               |
| LZOS K108 optical glass                    | `LZOS%20K108_Bassarab.csv` | [Bassarab et al. (2023)][ri-k108-lzos] |

[ri-ag]: https://refractiveindex.info/?shelf=main&book=Ag&page=Yang
[ri-al]: https://refractiveindex.info/?shelf=main&book=Al&page=Rakic
[ri-al2o3]: https://refractiveindex.info/?shelf=main&book=Al2O3&page=Kischkat
[ri-aln]: https://refractiveindex.info/?shelf=main&book=AlN&page=Kischkat
[ri-au]: https://refractiveindex.info/?shelf=main&book=Au&page=Olmon-ev
[ri-ge]: https://refractiveindex.info/?shelf=main&book=Ge&page=Burnett
[ri-hfo2]: https://refractiveindex.info/?shelf=main&book=HfO2&page=Franta
[ri-mgf2]: https://refractiveindex.info/?shelf=main&book=MgF2&page=Franta
[ri-si]: https://refractiveindex.info/?shelf=main&book=Si&page=Shkondin
[ri-si3n4]: https://refractiveindex.info/?shelf=main&book=Si3N4&page=Kischkat
[ri-sio2]: https://refractiveindex.info/?shelf=main&book=SiO2&page=Kischkat
[ri-ta2o5]: https://refractiveindex.info/?shelf=main&book=Ta2O5&page=Franta-2015
[ri-tin]: https://refractiveindex.info/?shelf=main&book=TiN&page=Beliaev-ALD
[ri-tio2]: https://refractiveindex.info/?shelf=main&book=TiO2&page=Kischkat
[ri-znse]: https://refractiveindex.info/?shelf=main&book=ZnSe&page=Querry
[ri-k108-lzos]: https://refractiveindex.info/?shelf=glass&book=K108-LZOS&page=Bassarab

Filenames identify the material and measurement source. The static generator assigns material indices in sorted
filename order, using the alias before the first underscore. For your own CSVs, use the `wl,n` and optional `wl,k`
format, with wavelengths in µm spanning the simulation grid. Use the same material indices and wavelength grid for a
checkpoint and its evaluation dataset.

Cite M. N. Polyanskiy, *Refractiveindex.info database of optical constants*, Scientific Data 11, 94 (2024), and the
original publications listed in the source records for the materials you use.
[Database and citation guidance](https://github.com/polyanskiy/refractiveindex.info-database) ·
[Data descriptor](https://doi.org/10.1038/s41597-023-02898-2) ·
[Download sources](multilayerai/scripts/download_refractive_indices.py)

The vectorized solver builds on Steven Byrnes' transfer-matrix implementation.
[tmm](https://github.com/sbyrnes321/tmm) ·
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
