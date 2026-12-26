# Geostat 3.0.0

A CLI for Cartesian geostatistical interpolation and analysis with NumPy and
SciPy. The project implements inverse distance weighting (IDW), ordinary
kriging, empirical variograms, sample block averaging and cross-validation.
It consumes the operator's measured CSV data, or an explicitly selected
synthetic demonstration.

## Requirements

- Python 3.10 or later.
- NumPy and SciPy (see requirements.txt).

On Fedora:

```bash
sudo dnf install python3-numpy python3-scipy
python3 main.py --help
```

Alternatively use a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Input

The default CSV schema is three numeric columns with a header:
`x,y,value`. The values must be finite. Coordinates are Cartesian in one
consistent unit, and observations must represent the same measured quantity.
Exactly coincident coordinates are combined by averaging their observations;
the report records how many duplicates were merged. At least three unique
locations are required by the CLI.

Use `--no-header` for headerless CSV. Zero-based `--x-col`, `--y-col` and
`--value-col` select alternative columns. Blank and invalid rows are counted;
`--strict-csv` aborts on invalid records. Malformed CSV syntax also aborts
rather than guessing field boundaries.

**CRS and distance:** Geostat uses planar Euclidean distances, not geodesic
distances. For geographical data, project longitude/latitude into an
appropriate local projected coordinate reference system before using the
tool. Do not treat raw longitude/latitude degrees as meters. The optional
`--crs` and `--coordinate-units` flags record labels only; they do not
validate the chosen projection or reproject the data.

## Interpolation

```bash
python3 main.py --input observations.csv --method idw --resolution 30 \
  --max-points 20 --power 2 --output idw.csv --json

python3 main.py --input observations.csv --method kriging --model spherical \
  --max-points 20 --max-lag 1000 --bins 15 --max-pairs 100000 \
  --output kriging.csv --report kriging-report.json

python3 main.py --input observations.csv --method block --block-size 100 \
  --empty-block missing --output blocks.csv
```

The first two produce point estimates. Ordinary kriging additionally reports
model-based prediction variance in squared value units. The block method
calculates **descriptive averages of observations falling within a block**,
not block kriging. It returns an empty CSV field where a block has no
observations. `--empty-block global` explicitly allows the global observed
mean as a fallback, and reports how often it was used; `--empty-block error`
instead aborts when an empty grid block is encountered. The global mean is
calculated from all observations, including observations outside the grid.

### Grid

By default, the grid spans the input extent. Override bounds with
`--xmin`, `--xmax`, `--ymin` and `--ymax`. Resolution represents the
number of intervals on each nondegenerate axis: the full grid has
(resolution + 1)² points when both axes have nonzero span. A zero-width
axis contributes one coordinate rather than repeated duplicate grid rows.

Grid bounds restrict the block-averaging domain, but do not discard training
observations for IDW/kriging. Predictions outside the observation footprint can
be extrapolations and should be interpreted with particular care.

### Variograms and kriging

The empirical estimator is half the mean squared difference between values
at a given lag. Each bin's representative lag is its mean observed distance.
Spherical, exponential and Gaussian models are supported, using a nugget,
partial sill and range. Exponential and Gaussian range parameters follow
the practical-range convention with an exponent factor of 3.

For small datasets, all unordered pairs are evaluated. For larger datasets,
a reproducible uniform sample of **all possible unordered pair ranks** is
selected before computing distances. Only sampled pairs within the lag
limit are used in the empirical variogram; therefore `--max-pairs` limits
evaluated pairs, not the number of eligible pairs. Very small lags may have
few sampled pairs. The report shows the total possible, evaluated, eligible
and per-bin pair counts. Increase the cap or adjust bins and lag if necessary.

Model fitting uses bounded least squares with normalized lag and semivariance
scales and bin-count weighting. Insufficient populated bins or failed
optimization are errors rather than reasons to silently supply a guessed
model. Constant observations are explicitly identified; their fitted model
has zero sill and no identified range. Reports include fit status, weighted
RMSE and warnings for potentially weakly identified ranges.

Ordinary kriging assumes a locally constant unknown mean and an isotropic
variogram model. The solver uses a normalized covariance system with
weights constrained to sum to one. It tries the unregularized system first,
then controlled diagonal jitter only if necessary. Reports count regularized
predictions, and variance is evaluated using the original covariance model.
Tiny negative variances from rounding are clipped to zero; unstable solutions
and materially negative variances are rejected. An exact observation is
returned directly with zero prediction variance; the nugget is not a
separate measurement-noise model in this implementation.

Prediction variance is conditional on the fitted variogram assumptions, not
a calibrated confidence interval. A numerical fit is not evidence that
stationarity, isotropy or model suitability hold for the real process.

## Cross-validation

```bash
python3 main.py --input observations.csv --method idw --validate \
  --folds 5 --cv-mode spatial --cv-block-size 500 --output idw.csv --json

python3 main.py --input observations.csv --method kriging --validate \
  --folds 5 --cv-mode spatial --cv-block-size 500 \
  --model exponential --bins 15 --max-pairs 100000 \
  --output kriging.csv --report validation.json
```

Random K-fold validation remains the default. Spatial validation groups
observations into rectangular cells (in coordinate units) and assigns whole
cells to test folds without splitting a cell. Cell sizes may be specified
or derived from the observation extent. At least the requested number of
populated cells is required. Cells are distributed to balance observation
counts; adjacent cells may still occur in different folds. This is grouped
spatial cross-validation, not buffered or region-wide independent validation.

Each fold builds its model from the training observations only. Kriging
refits the variogram using the same model, lag/bin and pair-cap settings as
the full fit (an unspecified lag is recalculated from each training extent).
Duplicate coordinates are combined before splitting. The report includes
fold sizes, fit details, coverage and missing predictions.

Metrics: MAE, RMSE, bias (prediction minus observation), and R². R² is null
when the observed values being evaluated are constant. Missing predictions
are excluded from error metrics, reported separately, and reduce coverage.
Blocks without training observations may have very low spatial validation
coverage, which is an informative limitation rather than an error to hide.

## Explicit demonstration

Version 3.0 no longer silently generates data when the input is omitted.
To run a deterministic, explicitly synthetic example:

```bash
python3 main.py --synthetic --synthetic-points 80 --method kriging \
  --resolution 10 --validate --output demo.csv --json
```

Synthetic sources are labeled in both text and JSON reports. No real-world
dataset or external data service is bundled; use your own observations.

## Resource controls

| Option | Default | Purpose |
| --- | ---: | --- |
| `--max-input-mib` | 64 | Limit input CSV file size before reading |
| `--max-observations` | 100,000 | Limit valid input records before aggregation |
| `--max-grid-points` | 100,000 | Limit total predicted grid points |
| `--max-pairs` | 100,000 | Limit unordered pairs evaluated per empirical variogram |
| `--max-points` | 20 | Limit local neighbors per prediction |
| `--max-validation-points` | 10,000 | Limit observations for cross-validation |

Pair sampling consumes memory proportional to observations plus sampled pairs,
rather than all possible pairs. Grid rows are generated and written one at a
time. Block means are precomputed once. Ordinary kriging still solves a small
dense system per grid point; increasing neighbor count or resolution can
greatly increase compute cost. The CLI caps kriging neighbors at 256, IDW
neighbors at 4096, raw observations at 1 million and grid rows and sampled
pairs at 1 million. Numeric values and Cartesian coordinates are bounded
to ±1e100 to avoid extreme floating-point overflow; pathological numeric
scales can still be unsuitable and may require preprocessing.

These are explicit input/algorithm bounds, not a process RSS or wall-time
guarantee. NumPy/SciPy BLAS threading, optimizer behavior, fold refits and
data geometry affect actual resource use. For a smaller Linux machine:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 main.py \
  --input observations.csv --method kriging --max-points 12 \
  --resolution 20 --max-pairs 20000 --output kriging.csv
```

## Exports and safety

CSV includes `x,y,predicted`, with an additional `variance` column for
kriging. Missing block values are empty fields. `--json` prints a JSON
report (stdout); warnings are sent to stderr. `--report FILE` writes the
same report to disk. It records source provenance, input and grid bounds,
settings, statistics, variogram and validation details, and missing/regularized
prediction counts. JSON contains no nonstandard NaN or Infinity values.

The input, output and report paths must be different (including existing hard
links and symlinks). Outputs are independently written to private temporary
files and atomically replaced on successful completion, so a failed
interpolation preserves an existing prediction file. The prediction CSV and
JSON report do not constitute a single multi-file transaction.

Exit codes: 0 success, 1 input/numerical/output error, 2 invalid CLI usage,
130 interruption.

## Testing

```bash
make test
# or
python3 -m unittest discover -s tests -v
```

The tests use synthetic observations only and check known IDW/kriging
solutions, finite metrics, model fitting, bounded pair enumeration,
duplicate handling, spatial cell integrity, fold settings, missing blocks,
provenance, input overwrite protection, and atomic output.

## Structure

```text
main.py                  CLI, CSV input, report and atomic exports
geostat.py               Interpolation, variogram and validation core
tests/test_geostat.py     Regression tests
requirements.txt
Makefile
README.md
CHANGELOG.md
LICENSE
```

The CLI preserves the existing interpolation methods and principal flags.
The old internal Python class signatures were reorganized; the CLI is the
supported entry point, not a stable library API.

## License

GNU General Public License v3. See LICENSE.
