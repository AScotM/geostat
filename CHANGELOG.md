# Changelog

## 3.0.0

- Separate CLI and numerical core, retain NumPy/SciPy.
- Make synthetic data explicit; report input source, skipped records and duplicates.
- Bound pair sampling before allocating distances or semivariances.
- Fit normalized, count-weighted variograms with explicit convergence and diagnostic status.
- Solve ordinary kriging in covariance form; report regularization and reject unstable variances.
- Retain IDW and block averaging; distinguish empty blocks from genuine predictions.
- Add grouped spatial cross-validation and preserve full-fit settings in training-fold fits.
- Report validation coverage and undefined metrics honestly.
- Add explicit observation, grid, pair and validation limits.
- Prevent input overwrites; publish CSV and JSON files atomically.
- Add regression tests, documented assumptions, requirements and Makefile.
