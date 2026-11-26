# Repository Memory

## Quick Index

- [Held-out evaluation](#held-out-evaluation) covers dataset identity and the two inverse evaluation protocols.

## Held-out evaluation

- New HDF5 files carry a dataset ID. Legacy readers hash a read-only mapping of the file they opened. This matters when a generator atomically replaces the pathname between training, scoring, and the overlap audit.
- A resumed inverse run can find a best checkpoint written after its last committed validation. Its epoch and reward must agree with the selection recorded in the resume checkpoint before the run uses its weights for TEST.
- Inverse training compares epochs with the configured validation objective and uses that same objective for the final TEST report. The standalone checkpoint evaluator uses vectorized TMM and a common L1 objective for comparisons across training methods. Use the same evaluation protocol when comparing scores.
- Target retention indices are local to the original static split. When regenerating the static file, regenerate its derived targets as well. Separate SFT and RL datasets need an upstream overlap audit in addition to any within-file filtering.
