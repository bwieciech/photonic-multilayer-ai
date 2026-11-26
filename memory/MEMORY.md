# Repository Memory

## Quick Index

- [Held-out evaluation](#held-out-evaluation) covers dataset identity and the two inverse evaluation protocols.
- [FANFormer](#fanformer) covers how spectral conditioning extends the paper's self-attention block.

## Held-out evaluation

- New HDF5 files carry a dataset ID. Legacy readers hash a read-only mapping of the file they opened. This matters when a generator atomically replaces the pathname between training, scoring, and the overlap audit.
- A resumed inverse run can find a best checkpoint written after its last committed validation. Its epoch and reward must agree with the selection recorded in the resume checkpoint before the run uses its weights for TEST.
- Inverse training compares epochs with the configured validation objective and uses that same objective for the final TEST report. The standalone checkpoint evaluator uses vectorized TMM and a common L1 objective for comparisons across training methods. Use the same evaluation protocol when comparing scores.
- Target retention indices are local to the original static split. When regenerating the static file, regenerate its derived targets as well. Separate SFT and RL datasets need an upstream overlap audit in addition to any within-file filtering.

## FANFormer

- The inverse designer extends the paper's self-attention equations to cross-attention. Each cross-attention block applies one learned Fourier map to the normalized decoder query and the spectral context. Context features are computed once and shared by keys and values. The residual carries the original decoder state.
- The periodic width is measured against the embedding, including for parallel predictor instances. The configured feed-forward hidden width is the width of each SwiGLU branch. At a fixed hidden width, the two architectures have different parameter counts.
