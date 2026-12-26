#!/usr/bin/env python3
"""Geostat: Cartesian spatial interpolation and validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TextIO

try:
    import numpy as np
    import scipy
    from geostat import (MODELS, MAX_MAGNITUDE, BlockPredictor, Bounds, DataPoint,
                         SimpleGeostat, create_synthetic_data, cross_validate)
except ImportError as error:
    print(f"Geostat requires NumPy and SciPy: {error}", file=sys.stderr)
    sys.exit(1)

VERSION = "3.0.0"


def load_csv(path: Path, args: argparse.Namespace) -> tuple[list[DataPoint], dict]:
    points = []
    skipped = blank = rows = 0
    columns = (args.x_col, args.y_col, args.value_col)
    # Check the open descriptor, avoiding FIFOs and unusual input types.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="utf-8-sig", newline="") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("CSV input must be a regular file")
        if info.st_size > args.max_input_mib * 1024 * 1024:
            raise ValueError("CSV exceeds --max-input-mib")
        reader = csv.reader(stream, strict=True)
        if not args.no_header:
            header = next(reader, None)
            if header is None or max(columns) >= len(header):
                raise ValueError("CSV header is missing or has insufficient columns")
        for row in reader:
            rows += 1
            if not row or not any(cell.strip() for cell in row):
                blank += 1
                continue
            try:
                point = DataPoint(*(row[index] for index in columns))
            except (ValueError, IndexError, TypeError) as error:
                if args.strict_csv:
                    raise ValueError(f"Invalid CSV record ending at line {reader.line_num}: {error}") from error
                skipped += 1
                continue
            if len(points) >= args.max_observations:
                raise ValueError("CSV exceeds --max-observations before duplicate aggregation")
            points.append(point)
    return points, {"kind": "csv", "path": str(path), "rows": rows,
                    "valid_rows": len(points), "skipped_rows": skipped, "blank_rows": blank,
                    "columns": {"x": columns[0], "y": columns[1], "value": columns[2]},
                    "header": not args.no_header}


@contextmanager
def atomic_output(path: Path) -> Iterator[TextIO]:
    """Do not publish partial results when interpolation or writing fails."""
    temporary: str | None = None
    try:
        # Keep the original convenience of creating output directories.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            yield stream
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def check_paths(args: argparse.Namespace) -> None:
    paths = [Path(name) for name in (args.input, args.output, args.report) if name is not None]
    for index, path in enumerate(paths):
        for other in paths[index + 1:]:
            same = path.resolve() == other.resolve()
            if not same and path.exists() and other.exists():
                same = os.path.samefile(path, other)
            if same:
                raise ValueError("Input, prediction output and JSON report must be different files")


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cartesian geostatistical interpolation and spatial validation.")
    parser.add_argument("--version", action="version", version=f"Geostat {VERSION}")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--input", metavar="CSV", help="Observed x, y, value CSV")
    sources.add_argument("--synthetic", action="store_true", help="Explicit synthetic demonstration; not real observations")
    parser.add_argument("--synthetic-points", type=int, help="Synthetic observation count (also selects synthetic mode)")
    parser.add_argument("--noise", type=float, default=0.1, help="Synthetic noise standard deviation")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--report", metavar="JSON", help="Write an atomic JSON report")
    parser.add_argument("--method", choices=("idw", "kriging", "block"), default="idw")
    parser.add_argument("--model", choices=MODELS, default="spherical")
    parser.add_argument("--resolution", type=int, default=20, help="Intervals per nondegenerate grid axis")
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--max-points", type=int, default=20, help="Maximum neighbors per IDW/kriging target")
    parser.add_argument("--block-size", type=float, default=10.0)
    parser.add_argument("--empty-block", choices=("missing", "global", "error"), default="missing")
    parser.add_argument("--max-lag", type=float, help="Maximum eligible variogram distance")
    parser.add_argument("--bins", type=int, default=15)
    parser.add_argument("--max-pairs", type=int, default=100_000, help="Maximum pair evaluations before lag filtering")
    parser.add_argument("--regularization", type=float, default=1e-10,
                        help="Initial normalized covariance jitter if the unadjusted solve fails")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-mode", choices=("random", "spatial"), default="random")
    parser.add_argument("--cv-block-size", type=float, help="Spatial CV grouping cell width in coordinate units")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-csv", action="store_true")
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--x-col", type=int, default=0, help="Zero-based x column index")
    parser.add_argument("--y-col", type=int, default=1, help="Zero-based y column index")
    parser.add_argument("--value-col", type=int, default=2, help="Zero-based value column index")
    parser.add_argument("--json", action="store_true", help="Print JSON report instead of text")
    parser.add_argument("--crs", help="Coordinate reference system label; no transformation is performed")
    parser.add_argument("--coordinate-units", help="Cartesian coordinate unit label (for example m)")
    parser.add_argument("--max-observations", type=int, default=100_000)
    parser.add_argument("--max-input-mib", type=int, default=64)
    parser.add_argument("--max-grid-points", type=int, default=100_000)
    parser.add_argument("--max-validation-points", type=int, default=10_000)
    for field in ("xmin", "xmax", "ymin", "ymax"):
        parser.add_argument("--" + field, type=float)
    return parser


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.input is not None and args.synthetic_points is not None:
        parser.error("--input cannot be combined with --synthetic-points")
    if args.input is None and not args.synthetic and args.synthetic_points is None:
        parser.error("Provide --input CSV, or explicitly select --synthetic for a demonstration")
    if args.input is not None and not args.input:
        parser.error("--input must not be empty")
    if not args.output or args.report == "":
        parser.error("Output paths must not be empty")
    limits = {
        "resolution": (1, 1000), "max_points": (1, 256 if args.method == "kriging" else 4096),
        "bins": (3, 1000), "max_pairs": (1, 1_000_000), "folds": (2, 100),
        "seed": (0, 2**32 - 1), "max_observations": (3, 1_000_000),
        "max_input_mib": (1, 1024), "max_grid_points": (1, 1_000_000),
        "max_validation_points": (3, 100_000),
        "x_col": (0, 1000), "y_col": (0, 1000), "value_col": (0, 1000),
        "synthetic_points": (3, 1_000_000),
    }
    for key, (low, high) in limits.items():
        value = getattr(args, key)
        if value is not None and not low <= value <= high:
            parser.error(f"--{key.replace('_', '-')} must be between {low} and {high}")
    if len({args.x_col, args.y_col, args.value_col}) != 3:
        parser.error("x, y and value columns must be distinct")
    for key in ("power", "block_size", "max_lag", "cv_block_size"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or not 0 < value <= MAX_MAGNITUDE):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if not math.isfinite(args.noise) or not 0 <= args.noise <= MAX_MAGNITUDE:
        parser.error("--noise must be nonnegative and finite")
    if not math.isfinite(args.regularization) or not 0 <= args.regularization <= 0.01:
        parser.error("--regularization must be between 0 and 0.01")
    if args.cv_block_size is not None and args.cv_mode != "spatial":
        parser.error("--cv-block-size requires --cv-mode spatial")
    if args.synthetic_points is not None and args.synthetic_points > args.max_observations:
        parser.error("--synthetic-points exceeds --max-observations")
    return args


def grid_bounds(geo: SimpleGeostat, args: argparse.Namespace) -> Bounds:
    default = geo.bounds
    return Bounds(**{name: getattr(args, name) if getattr(args, name) is not None else getattr(default, name)
                     for name in ("xmin", "xmax", "ymin", "ymax")})


def write_predictions(geo: SimpleGeostat, bounds: Bounds, args: argparse.Namespace, fit) -> dict:
    count = missing = 0
    block = BlockPredictor(geo.data, bounds, args.block_size, args.empty_block) if args.method == "block" else None
    with atomic_output(Path(args.output)) as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "predicted"] + (["variance"] if args.method == "kriging" else []))
        for x, y in bounds.coordinates(args.resolution):
            variance = None
            if args.method == "kriging":
                estimate, variance = geo.ordinary_kriging(x, y, fit.model, args.max_points, args.regularization)
            elif args.method == "idw":
                estimate = geo.idw(x, y, args.power, args.max_points)
            else:
                estimate = block.predict(x, y)
            if estimate is None:
                missing += 1
            elif not math.isfinite(estimate):
                raise ArithmeticError("Non-finite grid prediction")
            row = [x, y, estimate]
            if args.method == "kriging":
                if variance is None or not math.isfinite(variance) or variance < 0:
                    raise ArithmeticError("Invalid kriging variance")
                row.append(variance)
            writer.writerow(row)
            count += 1
    return {"predictions_written": count, "missing_predictions": missing,
            "nonmissing_predictions": count - missing, "coverage": (count - missing) / count,
            "regularized_predictions": geo.regularized_predictions, "max_jitter": geo.max_jitter,
            "global_mean_fallbacks": block.global_mean_fallbacks if block else 0,
            "output": str(Path(args.output))}


def display_report(report: dict) -> None:
    print(f"Geostat {VERSION}")
    print(f"Source: {report['source']['kind']}" + (" (synthetic demonstration)" if report["source"]["kind"] == "synthetic" else ""))
    print(f"Unique observations: {report['loaded_points']:,}")
    print(f"Duplicate coordinates merged: {report['duplicates_merged']:,}")
    print(f"Skipped CSV rows: {report['skipped_rows']:,}")
    print(f"Method: {report['method']}")
    if "variogram" in report:
        model = report["variogram"]
        print(f"Variogram: {model['model']} ({model['fit_status']})")
        print(f"Nugget: {model['nugget']:.6g}")
        print(f"Partial sill: {model['partial_sill']:.6g}")
        print(f"Range: {model['range']:.6g}")
        exp = model["experimental"]
        print(f"Pairs evaluated: {exp['evaluated_pairs']:,} of {exp['possible_pairs']:,}")
        print(f"Pairs within lag: {exp['eligible_pairs']:,}")
        for warning in model["warnings"]:
            print("Note:", warning)
    if "validation" in report:
        val = report["validation"]
        print(f"Validation: {val['mode']} / {val['folds']} folds")
        for metric in ("mae", "rmse", "bias", "r2"):
            value = val[metric]
            print(f"{metric.upper()}: " + (f"{value:.6g}" if value is not None else "undefined"))
        print(f"Validation coverage: {val['coverage']:.1%}")
        if val["global_mean_fallbacks"]:
            print(f"Validation global-mean fallbacks: {val['global_mean_fallbacks']:,}")
    print(f"Grid rows written: {report['predictions_written']:,}")
    print(f"Missing predictions: {report['missing_predictions']:,}")
    print(f"Regularized predictions: {report['regularized_predictions']:,}")
    if report["global_mean_fallbacks"]:
        print(f"Global-mean fallbacks: {report['global_mean_fallbacks']:,}")
    print(f"Output: {report['output']}")


def main(argv=None) -> int:
    args = parse_arguments(argv)
    try:
        check_paths(args)
        if args.input is not None:
            points, source = load_csv(Path(args.input), args)
        else:
            count = args.synthetic_points if args.synthetic_points is not None else min(200, args.max_observations)
            points = create_synthetic_data(count, args.seed, args.noise)
            source = {"kind": "synthetic", "generator": "sine-cosine plus Gaussian noise",
                      "seed": args.seed, "noise": args.noise, "valid_rows": count, "skipped_rows": 0}
        geo = SimpleGeostat(points, args.seed)
        del points
        if len(geo.data) < 3:
            raise ValueError("At least three unique observations required")
        bounds = grid_bounds(geo, args)
        grid_count = bounds.size(args.resolution)
        if grid_count > args.max_grid_points:
            raise ValueError(f"Grid would contain {grid_count:,} points; exceeds --max-grid-points")
        if args.validate and len(geo.data) > args.max_validation_points:
            raise ValueError("Observation count exceeds --max-validation-points")

        report = {"version": VERSION, "method": args.method, "source": source,
                  "loaded_points": len(geo.data), "skipped_rows": source["skipped_rows"],
                  "duplicates_merged": geo.duplicates, "statistics": geo.statistics_summary(),
                  "coordinate_system": {"distance": "Cartesian Euclidean", "crs": args.crs,
                                        "units": args.coordinate_units, "reprojected": False},
                  "settings": {"seed": args.seed, "resolution": args.resolution, "max_points": args.max_points,
                               "power": args.power, "model": args.model, "max_lag": args.max_lag,
                               "bins": args.bins, "max_pairs": args.max_pairs,
                               "regularization": args.regularization, "block_size": args.block_size,
                               "empty_block": args.empty_block},
                  "grid": {"bounds": bounds.as_dict(), "points": grid_count},
                  "libraries": {"numpy": np.__version__, "scipy": scipy.__version__}}
        if source["kind"] == "synthetic":
            print("Geostat: using synthetic demonstration data, not real observations", file=sys.stderr)
        if source["skipped_rows"]:
            print(f"Geostat: skipped {source['skipped_rows']} invalid CSV records", file=sys.stderr)
        fit = None
        if args.method == "kriging":
            fit = geo.fit_from_data(args.model, args.max_lag, args.bins, args.max_pairs)
            report["variogram"] = fit.as_dict()
        if args.validate:
            report["validation"] = cross_validate(
                geo.data, args.method, bounds, seed=args.seed, folds=args.folds, mode=args.cv_mode,
                cv_block_size=args.cv_block_size, maximum=args.max_points, power=args.power,
                model_type=args.model, max_lag=args.max_lag, bins=args.bins, max_pairs=args.max_pairs,
                regularization=args.regularization, block_size=args.block_size, empty=args.empty_block)
        # Ensure numerical metadata can be represented as standards-compliant JSON
        # before committing the grid output.
        json.dumps(report, allow_nan=False)
        report.update(write_predictions(geo, bounds, args, fit))
        if args.report:
            with atomic_output(Path(args.report)) as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
        if args.json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            display_report(report)
        return 0
    except (ValueError, OSError, ArithmeticError, RuntimeError, csv.Error, np.linalg.LinAlgError) as error:
        print(f"Geostat: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Geostat: interrupted", file=sys.stderr)
        sys.exit(130)
