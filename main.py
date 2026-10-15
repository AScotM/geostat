
#!/usr/bin/env python3

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree


VERSION = "2.0.0"
MODELS = ("spherical", "exponential", "gaussian")


@dataclass(frozen=True)
class DataPoint:
    x: float
    y: float
    value: float


@dataclass(frozen=True)
class VariogramModel:
    nugget: float
    sill: float
    range_param: float
    model_type: str = "spherical"

    def __post_init__(self):
        if self.model_type not in MODELS:
            raise ValueError("Unsupported variogram model")
        if not all(
            math.isfinite(v)
            for v in (self.nugget, self.sill, self.range_param)
        ):
            raise ValueError("Variogram parameters must be finite")
        if self.nugget < 0 or self.sill < 0:
            raise ValueError("Nugget and partial sill must be nonnegative")
        if self.range_param <= 0:
            raise ValueError("Range must be positive")

    @property
    def total_sill(self):
        return self.nugget + self.sill


@dataclass(frozen=True)
class VariogramResult:
    lags: np.ndarray
    semivariance: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class ValidationMetrics:
    count: int
    mae: float
    rmse: float
    bias: float
    r2: float

    def to_dict(self):
        return {
            "count": self.count,
            "mae": self.mae,
            "rmse": self.rmse,
            "bias": self.bias,
            "r2": self.r2,
        }


def variogram_function(h, model):
    h = np.asarray(h, dtype=float)

    r = model.range_param
    n = model.nugget
    s = model.sill

    if model.model_type == "spherical":
        ratio = h / r
        result = n + s * np.where(
            ratio < 1,
            1.5 * ratio - 0.5 * ratio ** 3,
            1.0,
        )
    elif model.model_type == "exponential":
        result = n + s * (-np.expm1(-3.0 * h / r))
    elif model.model_type == "gaussian":
        result = n + s * (-np.expm1(-3.0 * (h / r) ** 2))
    else:
        raise ValueError("Unknown variogram model")

    return np.where(h <= 0, 0.0, result)


def calculate_metrics(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if observed.size == 0 or observed.shape != predicted.shape:
        raise ValueError("Invalid validation arrays")

    residuals = predicted - observed

    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    bias = float(np.mean(residuals))

    total = float(np.sum((observed - np.mean(observed)) ** 2))
    error = float(np.sum(residuals ** 2))

    if total > 0:
        r2 = 1.0 - error / total
    else:
        r2 = 1.0 if error <= 1e-24 else 0.0

    return ValidationMetrics(
        count=int(observed.size),
        mae=mae,
        rmse=rmse,
        bias=bias,
        r2=float(r2),
    )


class SimpleGeostat:
    def __init__(self, random_seed=None):
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.data = []
        self.data_array = np.empty((0, 3), dtype=float)
        self.kdtree = None

    def clear_data(self):
        self.data.clear()
        self.data_array = np.empty((0, 3), dtype=float)
        self.kdtree = None

    def add_point(self, x, y, value):
        values = (float(x), float(y), float(value))

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Coordinates and values must be finite")

        self.data.append(DataPoint(*values))
        self._build_spatial_index()

    def set_data(self, points, aggregate_duplicates=True):
        cleaned = []

        for point in points:
            if isinstance(point, DataPoint):
                x, y, value = point.x, point.y, point.value
            else:
                x, y, value = point

            x = float(x)
            y = float(y)
            value = float(value)

            if not all(math.isfinite(v) for v in (x, y, value)):
                raise ValueError("Non-finite observation encountered")

            cleaned.append(DataPoint(x, y, value))

        if aggregate_duplicates:
            grouped = defaultdict(list)

            for point in cleaned:
                grouped[(point.x, point.y)].append(point.value)

            cleaned = [
                DataPoint(x, y, float(np.mean(values)))
                for (x, y), values in grouped.items()
            ]

        self.data = cleaned
        self._build_spatial_index()

    def _build_spatial_index(self):
        if not self.data:
            self.data_array = np.empty((0, 3), dtype=float)
            self.kdtree = None
            return

        self.data_array = np.asarray(
            [[p.x, p.y, p.value] for p in self.data],
            dtype=float,
        )

        self.kdtree = cKDTree(self.data_array[:, :2])

    def load_csv(
        self,
        filename,
        x_col=0,
        y_col=1,
        val_col=2,
        has_header=True,
        reset=True,
        strict=False,
        aggregate_duplicates=True,
    ):
        points = [] if reset else list(self.data)
        skipped = 0

        with open(filename, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)

            if has_header:
                next(reader, None)

            for line_number, row in enumerate(
                reader,
                start=2 if has_header else 1,
            ):
                if not row or not any(cell.strip() for cell in row):
                    continue

                try:
                    values = (
                        float(row[x_col]),
                        float(row[y_col]),
                        float(row[val_col]),
                    )

                    if not all(math.isfinite(v) for v in values):
                        raise ValueError("Non-finite value")

                    points.append(DataPoint(*values))
                except (ValueError, IndexError) as exc:
                    skipped += 1

                    if strict:
                        raise ValueError(
                            f"Invalid CSV row {line_number}: {exc}"
                        ) from exc

        self.set_data(points, aggregate_duplicates)
        return len(self.data), skipped

    def save_csv(self, filename, predictions, include_variance=False):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)

            if include_variance:
                writer.writerow(["x", "y", "predicted", "variance"])
            else:
                writer.writerow(["x", "y", "predicted"])

            count = 0

            for coordinates, result in predictions:
                x, y = coordinates

                if include_variance:
                    value, variance = result
                    writer.writerow([x, y, value, variance])
                else:
                    writer.writerow([x, y, result])

                count += 1

        return count

    def _require_data(self):
        if self.kdtree is None or len(self.data_array) == 0:
            raise ValueError("No observations loaded")

    def _neighbors(self, x, y, max_points=None):
        self._require_data()

        n = len(self.data_array)

        if max_points is None:
            indices = np.arange(n)
        else:
            if max_points < 1:
                raise ValueError("max_points must be positive")

            k = min(int(max_points), n)
            _, indices = self.kdtree.query([x, y], k=k)
            indices = np.atleast_1d(indices).astype(int)

        neighbors = self.data_array[indices]

        distances = np.hypot(
            neighbors[:, 0] - x,
            neighbors[:, 1] - y,
        )

        return neighbors, distances

    def idw(
        self,
        target_x,
        target_y,
        power=2.0,
        max_points=None,
        data_source=None,
    ):
        if not math.isfinite(power) or power <= 0:
            raise ValueError("IDW power must be positive and finite")

        if data_source is None:
            neighbors, distances = self._neighbors(
                target_x,
                target_y,
                max_points,
            )
        else:
            source = np.asarray(
                [
                    [p.x, p.y, p.value]
                    if isinstance(p, DataPoint)
                    else p
                    for p in data_source
                ],
                dtype=float,
            )

            if source.size == 0:
                raise ValueError("Empty interpolation dataset")

            source = source.reshape(-1, 3)

            distances = np.hypot(
                source[:, 0] - target_x,
                source[:, 1] - target_y,
            )

            if max_points is not None:
                if max_points < 1:
                    raise ValueError("max_points must be positive")

                indices = np.argsort(distances)[:max_points]
                source = source[indices]
                distances = distances[indices]

            neighbors = source

        exact = np.flatnonzero(distances <= 1e-12)

        if exact.size:
            return float(np.mean(neighbors[exact, 2]))

        scaled = distances / np.min(distances)
        weights = np.power(scaled, -power)

        weight_sum = float(np.sum(weights))

        if not math.isfinite(weight_sum) or weight_sum <= 0:
            raise ArithmeticError("Invalid IDW weights")

        return float(
            np.dot(weights, neighbors[:, 2]) / weight_sum
        )

    def create_grid(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        resolution,
    ):
        if not all(
            math.isfinite(v)
            for v in (xmin, xmax, ymin, ymax)
        ):
            raise ValueError("Grid bounds must be finite")

        if xmin >= xmax or ymin >= ymax:
            raise ValueError("Invalid grid bounds")

        if resolution < 1:
            raise ValueError("Resolution must be positive")

        for x in np.linspace(xmin, xmax, resolution + 1):
            for y in np.linspace(ymin, ymax, resolution + 1):
                yield float(x), float(y)

    def experimental_variogram(
        self,
        max_lag,
        n_bins=20,
        max_pairs=None,
    ):
        self._require_data()

        if max_lag <= 0 or n_bins < 1:
            raise ValueError("Invalid variogram configuration")

        if len(self.data_array) < 2:
            return VariogramResult(
                np.array([]),
                np.array([]),
                np.array([], dtype=int),
            )

        pairs = np.asarray(
            list(self.kdtree.query_pairs(max_lag)),
            dtype=int,
        )

        if pairs.size == 0:
            return VariogramResult(
                np.array([]),
                np.array([]),
                np.array([], dtype=int),
            )

        pairs = pairs.reshape(-1, 2)

        if max_pairs is not None:
            if max_pairs < 1:
                raise ValueError("max_pairs must be positive")

            if len(pairs) > max_pairs:
                selected = self.rng.choice(
                    len(pairs),
                    size=max_pairs,
                    replace=False,
                )
                pairs = pairs[selected]

        first = self.data_array[pairs[:, 0]]
        second = self.data_array[pairs[:, 1]]

        distances = np.linalg.norm(
            first[:, :2] - second[:, :2],
            axis=1,
        )

        semivariances = 0.5 * (
            first[:, 2] - second[:, 2]
        ) ** 2

        edges = np.linspace(0, max_lag, n_bins + 1)

        indices = np.searchsorted(
            edges,
            distances,
            side="right",
        ) - 1

        indices = np.clip(indices, 0, n_bins - 1)

        counts = np.bincount(indices, minlength=n_bins)

        sums = np.bincount(
            indices,
            weights=semivariances,
            minlength=n_bins,
        )

        distance_sums = np.bincount(
            indices,
            weights=distances,
            minlength=n_bins,
        )

        valid = counts > 0

        return VariogramResult(
            lags=distance_sums[valid] / counts[valid],
            semivariance=sums[valid] / counts[valid],
            counts=counts[valid],
        )

    def fit_variogram_model(
        self,
        lags,
        gamma,
        model_type="spherical",
        counts=None,
    ):
        if model_type not in MODELS:
            raise ValueError("Unknown variogram model")

        lags = np.asarray(lags, dtype=float)
        gamma = np.asarray(gamma, dtype=float)

        if lags.shape != gamma.shape:
            raise ValueError("Variogram arrays must have equal shapes")

        if lags.ndim != 1 or len(lags) < 3:
            raise ValueError("At least three lag bins are required")

        if not np.all(np.isfinite(lags)):
            raise ValueError("Invalid lag distances")

        if not np.all(np.isfinite(gamma)):
            raise ValueError("Invalid semivariances")

        if np.any(lags <= 0) or np.any(gamma < 0):
            raise ValueError("Invalid variogram observations")

        if counts is None:
            sigma = None
        else:
            counts = np.asarray(counts, dtype=float)

            if counts.shape != lags.shape:
                raise ValueError("Invalid variogram bin counts")

            if np.any(counts <= 0):
                raise ValueError("Bin counts must be positive")

            sigma = 1.0 / np.sqrt(counts)

        nugget_initial = max(0.0, float(np.min(gamma)))
        total_initial = max(float(np.max(gamma)), 1e-10)
        sill_initial = max(
            total_initial - nugget_initial,
            1e-10,
        )

        range_initial = max(
            float(np.max(lags)) * 0.5,
            1e-8,
        )

        def fitted_function(h, nugget, sill, range_param):
            model = VariogramModel(
                nugget,
                sill,
                range_param,
                model_type,
            )
            return variogram_function(h, model)

        try:
            parameters, _ = curve_fit(
                fitted_function,
                lags,
                gamma,
                p0=[
                    nugget_initial,
                    sill_initial,
                    range_initial,
                ],
                bounds=(
                    [0.0, 0.0, 1e-10],
                    [np.inf, np.inf, np.inf],
                ),
                sigma=sigma,
                maxfev=20000,
            )

            return VariogramModel(
                nugget=float(parameters[0]),
                sill=float(parameters[1]),
                range_param=float(parameters[2]),
                model_type=model_type,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            return VariogramModel(
                nugget=nugget_initial,
                sill=sill_initial,
                range_param=range_initial,
                model_type=model_type,
            )

    def fit_from_data(
        self,
        model_type="spherical",
        max_lag=None,
        n_bins=15,
        max_pairs=100000,
    ):
        self._require_data()

        coordinates = self.data_array[:, :2]
        span = np.ptp(coordinates, axis=0)
        diagonal = float(np.linalg.norm(span))

        if diagonal <= 0:
            raise ValueError("Observations have no spatial extent")

        if max_lag is None:
            max_lag = diagonal * 0.5

        experimental = self.experimental_variogram(
            max_lag,
            n_bins,
            max_pairs,
        )

        model = self.fit_variogram_model(
            experimental.lags,
            experimental.semivariance,
            model_type,
            experimental.counts,
        )

        return model, experimental

    def ordinary_kriging(
        self,
        target_x,
        target_y,
        variogram_model,
        max_points=20,
        regularization=1e-10,
    ):
        if max_points < 1:
            raise ValueError("max_points must be positive")

        if regularization < 0:
            raise ValueError("Regularization must be nonnegative")

        neighbors, distances = self._neighbors(
            target_x,
            target_y,
            max_points,
        )

        exact = np.flatnonzero(distances <= 1e-12)

        if exact.size:
            return float(
                np.mean(neighbors[exact, 2])
            ), 0.0

        n = len(neighbors)

        if n == 1:
            return (
                float(neighbors[0, 2]),
                float(
                    variogram_function(
                        distances[0],
                        variogram_model,
                    )
                ) * 2.0,
            )

        coordinates = neighbors[:, :2]

        differences = (
            coordinates[:, None, :]
            - coordinates[None, :, :]
        )

        pair_distances = np.linalg.norm(
            differences,
            axis=2,
        )

        gamma_matrix = variogram_function(
            pair_distances,
            variogram_model,
        )

        np.fill_diagonal(gamma_matrix, 0.0)

        rhs = variogram_function(
            distances,
            variogram_model,
        )

        system = np.zeros((n + 1, n + 1), dtype=float)

        system[:n, :n] = gamma_matrix
        system[:n, n] = 1.0
        system[n, :n] = 1.0

        target = np.empty(n + 1, dtype=float)
        target[:n] = rhs
        target[n] = 1.0

        scale = max(
            variogram_model.total_sill,
            1.0,
        )

        attempts = (
            0.0,
            regularization * scale,
            max(regularization, 1e-8) * scale,
            1e-6 * scale,
        )

        solution = None

        for adjustment in attempts:
            candidate = system.copy()

            if adjustment > 0:
                candidate[:n, :n] += (
                    np.eye(n) * adjustment
                )

            try:
                candidate_solution = np.linalg.solve(
                    candidate,
                    target,
                )

                if np.all(np.isfinite(candidate_solution)):
                    solution = candidate_solution
                    break
            except np.linalg.LinAlgError:
                continue

        if solution is None:
            raise np.linalg.LinAlgError(
                "Unable to solve kriging system"
            )

        weights = solution[:n]
        multiplier = solution[n]

        prediction = float(
            np.dot(weights, neighbors[:, 2])
        )

        variance = float(
            np.dot(weights, rhs) + multiplier
        )

        return prediction, max(0.0, variance)

    def block_average(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        block_size=10.0,
    ):
        if block_size <= 0:
            raise ValueError("Block size must be positive")

        if xmin >= xmax or ymin >= ymax:
            raise ValueError("Invalid block boundaries")

        blocks = defaultdict(list)

        nx = max(1, math.ceil((xmax - xmin) / block_size))
        ny = max(1, math.ceil((ymax - ymin) / block_size))

        for point in self.data:
            if not (
                xmin <= point.x <= xmax
                and ymin <= point.y <= ymax
            ):
                continue

            bx = min(
                int((point.x - xmin) / block_size),
                nx - 1,
            )

            by = min(
                int((point.y - ymin) / block_size),
                ny - 1,
            )

            blocks[(bx, by)].append(point.value)

        result = {}

        for (bx, by), values in blocks.items():
            center_x = min(
                xmin + (bx + 0.5) * block_size,
                xmax,
            )

            center_y = min(
                ymin + (by + 0.5) * block_size,
                ymax,
            )

            result[(center_x, center_y)] = float(
                np.mean(values)
            )

        return result

    def predict_grid_idw(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        resolution,
        power=2.0,
        max_points=None,
    ):
        for x, y in self.create_grid(
            xmin,
            xmax,
            ymin,
            ymax,
            resolution,
        ):
            yield (
                (x, y),
                self.idw(x, y, power, max_points),
            )

    def predict_grid_kriging(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        resolution,
        variogram_model,
        max_points=20,
    ):
        for x, y in self.create_grid(
            xmin,
            xmax,
            ymin,
            ymax,
            resolution,
        ):
            yield (
                (x, y),
                self.ordinary_kriging(
                    x,
                    y,
                    variogram_model,
                    max_points,
                ),
            )

    def predict_grid_block(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        resolution,
        block_size=10.0,
    ):
        self._require_data()

        if block_size <= 0:
            raise ValueError("Block size must be positive")

        nx = max(1, math.ceil((xmax - xmin) / block_size))
        ny = max(1, math.ceil((ymax - ymin) / block_size))

        blocks = defaultdict(list)

        for point in self.data:
            if (
                xmin <= point.x <= xmax
                and ymin <= point.y <= ymax
            ):
                bx = min(
                    int((point.x - xmin) / block_size),
                    nx - 1,
                )

                by = min(
                    int((point.y - ymin) / block_size),
                    ny - 1,
                )

                blocks[(bx, by)].append(point.value)

        global_mean = float(
            np.mean(self.data_array[:, 2])
        )

        for x, y in self.create_grid(
            xmin,
            xmax,
            ymin,
            ymax,
            resolution,
        ):
            bx = min(
                int((x - xmin) / block_size),
                nx - 1,
            )

            by = min(
                int((y - ymin) / block_size),
                ny - 1,
            )

            values = blocks.get((bx, by))

            prediction = (
                float(np.mean(values))
                if values
                else global_mean
            )

            yield (x, y), prediction

    def statistics_summary(self):
        self._require_data()

        values = self.data_array[:, 2]
        coordinates = self.data_array[:, :2]

        return {
            "n_points": int(len(values)),
            "mean": float(np.mean(values)),
            "variance": float(np.var(values)),
            "std_dev": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median": float(np.median(values)),
            "x_range_min": float(np.min(coordinates[:, 0])),
            "x_range_max": float(np.max(coordinates[:, 0])),
            "y_range_min": float(np.min(coordinates[:, 1])),
            "y_range_max": float(np.max(coordinates[:, 1])),
        }

    def _fold_indices(self, k_folds):
        self._require_data()

        n = len(self.data)

        if n < 3:
            raise ValueError(
                "At least three observations required"
            )

        if k_folds < 2:
            raise ValueError("At least two folds required")

        k_folds = min(k_folds, n)

        indices = self.rng.permutation(n)

        return np.array_split(indices, k_folds)

    def cross_validate_idw(
        self,
        power=2.0,
        k_folds=5,
        max_points=None,
    ):
        folds = self._fold_indices(k_folds)

        observed = []
        predicted = []

        all_indices = np.arange(len(self.data))

        for test_indices in folds:
            train_indices = np.setdiff1d(
                all_indices,
                test_indices,
            )

            train_data = [
                self.data[int(i)]
                for i in train_indices
            ]

            for index in test_indices:
                point = self.data[int(index)]

                estimate = self.idw(
                    point.x,
                    point.y,
                    power,
                    max_points,
                    train_data,
                )

                observed.append(point.value)
                predicted.append(estimate)

        return calculate_metrics(observed, predicted)

    def cross_validate_kriging(
        self,
        variogram_model=None,
        k_folds=5,
        max_points=20,
        refit_variogram=True,
        model_type="spherical",
    ):
        if not refit_variogram and variogram_model is None:
            raise ValueError(
                "A fixed variogram model is required"
            )

        folds = self._fold_indices(k_folds)

        observed = []
        predicted = []

        all_indices = np.arange(len(self.data))

        for test_indices in folds:
            train_indices = np.setdiff1d(
                all_indices,
                test_indices,
            )

            train_data = [
                self.data[int(i)]
                for i in train_indices
            ]

            temporary = SimpleGeostat(
                random_seed=self.random_seed
            )

            temporary.set_data(train_data)

            if refit_variogram:
                try:
                    current_model, _ = temporary.fit_from_data(
                        model_type=model_type
                    )
                except ValueError as exc:
                    raise ValueError(
                        "Unable to fit training-fold variogram"
                    ) from exc
            else:
                current_model = variogram_model

            for index in test_indices:
                point = self.data[int(index)]

                estimate, _ = temporary.ordinary_kriging(
                    point.x,
                    point.y,
                    current_model,
                    max_points,
                )

                observed.append(point.value)
                predicted.append(estimate)

        return calculate_metrics(observed, predicted)


def create_synthetic_data(
    count=200,
    seed=42,
    noise=0.1,
):
    if count < 3:
        raise ValueError("At least three points required")

    rng = np.random.default_rng(seed)

    x = rng.uniform(0, 100, count)
    y = rng.uniform(0, 100, count)

    values = (
        np.sin(x / 20)
        * np.cos(y / 20)
        + rng.normal(0, noise, count)
    )

    return [
        DataPoint(
            float(px),
            float(py),
            float(value),
        )
        for px, py, value in zip(x, y, values)
    ]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Geostatistical interpolation and analysis"
    )

    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--input")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument(
        "--method",
        choices=("idw", "kriging", "block"),
        default="idw",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="spherical",
    )
    parser.add_argument("--resolution", type=int, default=20)
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--max-points", type=int, default=20)
    parser.add_argument("--block-size", type=float, default=10.0)
    parser.add_argument("--max-lag", type=float)
    parser.add_argument("--bins", type=int, default=15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-points", type=int, default=200)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--strict-csv", action="store_true")
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--xmin", type=float)
    parser.add_argument("--xmax", type=float)
    parser.add_argument("--ymin", type=float)
    parser.add_argument("--ymax", type=float)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    geo = SimpleGeostat(random_seed=args.seed)

    if args.input:
        loaded, skipped = geo.load_csv(
            args.input,
            has_header=not args.no_header,
            strict=args.strict_csv,
        )
    else:
        geo.set_data(
            create_synthetic_data(
                count=args.synthetic_points,
                seed=args.seed,
            )
        )
        loaded = len(geo.data)
        skipped = 0

    if loaded < 3:
        raise ValueError(
            "At least three unique observations required"
        )

    summary = geo.statistics_summary()

    xmin = (
        args.xmin
        if args.xmin is not None
        else summary["x_range_min"]
    )

    xmax = (
        args.xmax
        if args.xmax is not None
        else summary["x_range_max"]
    )

    ymin = (
        args.ymin
        if args.ymin is not None
        else summary["y_range_min"]
    )

    ymax = (
        args.ymax
        if args.ymax is not None
        else summary["y_range_max"]
    )

    report = {
        "version": VERSION,
        "method": args.method,
        "loaded_points": loaded,
        "skipped_rows": skipped,
        "statistics": summary,
    }

    model = None

    if args.method == "kriging":
        model, experimental = geo.fit_from_data(
            model_type=args.model,
            max_lag=args.max_lag,
            n_bins=args.bins,
        )

        report["variogram"] = {
            "model": model.model_type,
            "nugget": model.nugget,
            "partial_sill": model.sill,
            "total_sill": model.total_sill,
            "range": model.range_param,
            "bins": len(experimental.lags),
        }

    if args.validate:
        if args.method == "idw":
            metrics = geo.cross_validate_idw(
                power=args.power,
                k_folds=args.folds,
                max_points=args.max_points,
            )

            report["validation"] = metrics.to_dict()

        elif args.method == "kriging":
            metrics = geo.cross_validate_kriging(
                variogram_model=model,
                k_folds=args.folds,
                max_points=args.max_points,
                refit_variogram=True,
                model_type=args.model,
            )

            report["validation"] = metrics.to_dict()

    if args.method == "idw":
        predictions = geo.predict_grid_idw(
            xmin,
            xmax,
            ymin,
            ymax,
            args.resolution,
            args.power,
            args.max_points,
        )
        include_variance = False

    elif args.method == "kriging":
        predictions = geo.predict_grid_kriging(
            xmin,
            xmax,
            ymin,
            ymax,
            args.resolution,
            model,
            args.max_points,
        )
        include_variance = True

    else:
        predictions = geo.predict_grid_block(
            xmin,
            xmax,
            ymin,
            ymax,
            args.resolution,
            args.block_size,
        )
        include_variance = False

    report["predictions_written"] = geo.save_csv(
        args.output,
        predictions,
        include_variance,
    )

    report["output"] = str(Path(args.output).resolve())

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Geostat v{VERSION}")
        print(f"Observations: {loaded}")
        print(f"Skipped CSV rows: {skipped}")
        print(f"Method: {args.method}")

        if model:
            print(f"Variogram: {model.model_type}")
            print(f"Nugget: {model.nugget:.6f}")
            print(f"Partial sill: {model.sill:.6f}")
            print(f"Range: {model.range_param:.6f}")

        if "validation" in report:
            metrics = report["validation"]

            print(f"MAE: {metrics['mae']:.6f}")
            print(f"RMSE: {metrics['rmse']:.6f}")
            print(f"Bias: {metrics['bias']:.6f}")
            print(f"R2: {metrics['r2']:.6f}")

        print(
            f"Predictions written: "
            f"{report['predictions_written']}"
        )

        print(f"Output: {report['output']}")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
