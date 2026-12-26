"""Numerical core for Geostat (GPL-3.0). All distances are Cartesian."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

MODELS = ("spherical", "exponential", "gaussian")
# A generous guard against overflow in differences, squares and sums.
MAX_MAGNITUDE = 1e100


def finite_number(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
        raise ValueError(f"{name} must be finite and within ±{MAX_MAGNITUDE:g}")
    return value


@dataclass(frozen=True, slots=True)
class DataPoint:
    x: float
    y: float
    value: float

    def __post_init__(self):
        for name in ("x", "y", "value"):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class VariogramModel:
    nugget: float
    sill: float  # Partial sill, excluding the nugget.
    range_param: float
    model_type: str = "spherical"

    def __post_init__(self):
        if self.model_type not in MODELS:
            raise ValueError("Unsupported variogram model")
        if not all(math.isfinite(v) for v in (self.nugget, self.sill, self.range_param, self.total_sill)):
            raise ValueError("Variogram parameters must be finite")
        if self.nugget < 0 or self.sill < 0 or self.range_param <= 0:
            raise ValueError("Invalid variogram parameters")

    @property
    def total_sill(self) -> float:
        return self.nugget + self.sill

    def as_dict(self) -> dict:
        return {"model": self.model_type, "nugget": self.nugget, "partial_sill": self.sill,
                "total_sill": self.total_sill, "range": self.range_param}


@dataclass(frozen=True, slots=True)
class VariogramResult:
    lags: np.ndarray
    semivariance: np.ndarray
    counts: np.ndarray
    possible_pairs: int
    evaluated_pairs: int
    eligible_pairs: int
    max_lag: float
    requested_bins: int

    def as_dict(self) -> dict:
        return {
            "possible_pairs": self.possible_pairs, "evaluated_pairs": self.evaluated_pairs,
            "eligible_pairs": self.eligible_pairs, "sampled": self.evaluated_pairs < self.possible_pairs,
            "max_lag": self.max_lag, "requested_bins": self.requested_bins,
            "bin_data": [{"lag": float(lag), "semivariance": float(gamma), "count": int(count)}
                         for lag, gamma, count in zip(self.lags, self.semivariance, self.counts)],
        }


@dataclass(frozen=True, slots=True)
class FitResult:
    model: VariogramModel
    experimental: VariogramResult
    status: str
    weighted_rmse: float | None
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {**self.model.as_dict(), "fit_status": self.status, "weighted_rmse": self.weighted_rmse,
                "warnings": list(self.warnings), "experimental": self.experimental.as_dict()}


@dataclass(frozen=True, slots=True)
class Bounds:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def __post_init__(self):
        for name in ("xmin", "xmax", "ymin", "ymax"):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if self.xmin > self.xmax or self.ymin > self.ymax:
            raise ValueError("Grid minimum cannot exceed maximum")

    def contains(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def size(self, resolution: int) -> int:
        if resolution < 1:
            raise ValueError("Resolution must be positive")
        return (1 if self.xmin == self.xmax else resolution + 1) * (
            1 if self.ymin == self.ymax else resolution + 1)

    def coordinates(self, resolution: int) -> Iterator[tuple[float, float]]:
        self.size(resolution)
        xs = np.linspace(self.xmin, self.xmax, 1 if self.xmin == self.xmax else resolution + 1)
        ys = np.linspace(self.ymin, self.ymax, 1 if self.ymin == self.ymax else resolution + 1)
        for x in xs:
            for y in ys:
                yield float(x), float(y)

    def as_dict(self) -> dict:
        return {"xmin": self.xmin, "xmax": self.xmax, "ymin": self.ymin, "ymax": self.ymax}


def variogram_function(h, model: VariogramModel):
    h = np.asarray(h, dtype=float)
    if not np.all(np.isfinite(h)) or np.any(h < 0):
        raise ValueError("Lag distances must be finite and nonnegative")
    r = model.range_param
    # Limit ratios before powers to avoid overflow far beyond the model range.
    if model.model_type == "spherical":
        ratio = np.minimum(h, r) / r
        shape = 1.5 * ratio - 0.5 * ratio ** 3
    else:
        with np.errstate(over="ignore"):
            ratio = np.minimum(h / r, 350.0)
        exponent = ratio if model.model_type == "exponential" else ratio ** 2
        shape = -np.expm1(-3.0 * exponent)
    return np.where(h == 0, 0.0, model.nugget + model.sill * shape)


def calculate_metrics(observed, predicted) -> dict:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape:
        raise ValueError("Validation arrays must have matching one-dimensional shapes")
    if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(predicted))):
        raise ValueError("Non-finite validation values")
    if observed.size == 0:
        return {"count": 0, "mae": None, "rmse": None, "bias": None, "r2": None}
    with np.errstate(over="raise", invalid="raise"):
        residuals = predicted - observed
        error = float(np.sum(residuals ** 2))
        total = float(np.sum((observed - np.mean(observed)) ** 2))
        r2 = 1.0 - error / total if total > 0 else None
        if r2 is not None and not math.isfinite(r2):
            raise ArithmeticError("R² exceeds finite floating-point range")
        return {"count": int(observed.size), "mae": float(np.mean(np.abs(residuals))),
                "rmse": float(np.sqrt(np.mean(residuals ** 2))), "bias": float(np.mean(residuals)),
                "r2": r2}


def aggregate_points(points) -> tuple[np.ndarray, int]:
    """Average exactly coincident coordinates; keep deterministic input order."""
    grouped: dict[tuple[float, float], list[float]] = defaultdict(list)
    count = 0
    for point in points:
        if not isinstance(point, DataPoint):
            point = DataPoint(*point)
        grouped[(point.x, point.y)].append(point.value)
        count += 1
    data = np.asarray([(x, y, math.fsum(values) / len(values))
                       for (x, y), values in grouped.items()], dtype=float).reshape(-1, 3)
    return data, count - len(data)


def sample_pairs(n: int, maximum: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Uniform sample of unordered pair ranks, never materializing all pairs."""
    if maximum < 1:
        raise ValueError("Pair cap must be positive")
    total = n * (n - 1) // 2
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, total
    size = min(maximum, total)
    if size == total:
        ranks = np.arange(total, dtype=np.int64)
    else:
        ranks = np.asarray(random.Random(seed).sample(range(total), size), dtype=np.int64)
    # Pair ranks follow row-major upper-triangular order:
    # (0,1), (0,2), ... (1,2), ... . Only O(n + cap) memory.
    rows = np.arange(n, dtype=np.int64)
    starts = rows * (2 * n - rows - 1) // 2
    first = np.searchsorted(starts, ranks, side="right") - 1
    second = first + 1 + ranks - starts[first]
    return first, second, total


def experimental_variogram(data: np.ndarray, max_lag: float, n_bins: int,
                           max_pairs: int, seed: int) -> VariogramResult:
    if not math.isfinite(max_lag) or max_lag <= 0 or n_bins < 1:
        raise ValueError("Invalid variogram lag or bin count")
    first, second, total = sample_pairs(len(data), max_pairs, seed)
    evaluated = len(first)
    deltas = data[first, :2] - data[second, :2]
    distances = np.hypot(deltas[:, 0], deltas[:, 1])
    eligible = (distances > 0) & (distances <= max_lag)
    distances = distances[eligible]
    differences = data[first[eligible], 2] - data[second[eligible], 2]
    with np.errstate(over="raise", invalid="raise"):
        semivariances = 0.5 * differences ** 2
        # The right-hand edge belongs to the last bin, not a new bin.
        indices = np.minimum((distances / max_lag * n_bins).astype(int), n_bins - 1)
        counts = np.bincount(indices, minlength=n_bins)
        sums = np.bincount(indices, weights=semivariances, minlength=n_bins)
        distance_sums = np.bincount(indices, weights=distances, minlength=n_bins)
        valid = counts > 0
        return VariogramResult(distance_sums[valid] / counts[valid], sums[valid] / counts[valid],
                               counts[valid], total, evaluated, len(distances), max_lag, n_bins)


def fit_variogram(data: np.ndarray, model_type: str, max_lag: float | None,
                  n_bins: int, max_pairs: int, seed: int) -> FitResult:
    if model_type not in MODELS:
        raise ValueError("Unsupported variogram model")
    spans = np.ptp(data[:, :2], axis=0)
    diagonal = float(np.hypot(*spans))
    if diagonal <= 0:
        raise ValueError("Observations have no spatial extent")
    lag_limit = max_lag if max_lag is not None else diagonal / 2
    exp = experimental_variogram(data, lag_limit, n_bins, max_pairs, seed)
    if np.all(data[:, 2] == data[0, 2]):
        return FitResult(VariogramModel(0.0, 0.0, lag_limit, model_type), exp,
                         "constant", 0.0, ("All observed values are constant; range is not identified.",))
    if len(exp.lags) < 3 or not np.any(exp.semivariance > 0):
        raise ValueError("At least three populated lag bins with nonzero variation are required; "
                         "increase --max-pairs/--max-lag or adjust --bins")

    # Fit dimensionless parameters to improve conditioning across units.
    h_scale = float(np.max(exp.lags))
    gamma_scale = float(np.max(exp.semivariance))
    h = exp.lags / h_scale
    gamma = exp.semivariance / gamma_scale
    weights = np.sqrt(exp.counts / np.max(exp.counts))
    nugget = max(0.0, float(np.min(gamma)) / 2)
    sill = max(float(np.max(gamma)) - nugget, 1e-8)

    def residual(parameters):
        model = VariogramModel(*map(float, parameters), model_type)
        return weights * (variogram_function(h, model) - gamma)

    result = least_squares(residual, [nugget, sill, 0.5],
                           bounds=([0.0, 0.0, 1e-8], [np.inf, np.inf, 1000.0]),
                           max_nfev=3000)
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError("Variogram optimization did not converge; no provisional model was published")

    n, s, r = result.x
    model = VariogramModel(float(n * gamma_scale), float(s * gamma_scale),
                           float(r * h_scale), model_type)
    fitted = variogram_function(exp.lags, model)
    rmse = float(np.sqrt(np.average(((fitted - exp.semivariance) / gamma_scale) ** 2,
                                    weights=exp.counts)) * gamma_scale)
    if not math.isfinite(rmse):
        raise ArithmeticError("Non-finite variogram fit residual")
    warnings = []
    if len(exp.lags) == 3:
        warnings.append("Only three populated bins for three fitted parameters; fit may be weakly identified.")
    if model.range_param > h_scale:
        warnings.append("Estimated range exceeds the largest observed mean lag; range may be weakly identified.")
    if exp.evaluated_pairs < exp.possible_pairs:
        warnings.append("Variogram is estimated from sampled pairs; narrow lags may have low support.")
    return FitResult(model, exp, "converged", rmse, tuple(warnings))


class SimpleGeostat:
    def __init__(self, points, random_seed: int = 42):
        self.data, self.duplicates = aggregate_points(points)
        if len(self.data) == 0:
            raise ValueError("No observations")
        self.seed = random_seed
        # cKDTree works on normalized coordinates; compute distances in original units.
        self.origin = self.data[:, :2].min(axis=0)
        self.scale = float(np.max(np.ptp(self.data[:, :2], axis=0))) or 1.0
        self.tree = cKDTree((self.data[:, :2] - self.origin) / self.scale)
        self.exact = {(float(x), float(y)): float(value) for x, y, value in self.data}
        self.regularized_predictions = 0
        self.max_jitter = 0.0

    @property
    def bounds(self) -> Bounds:
        x, y = self.data[:, :2].min(axis=0)
        xmax, ymax = self.data[:, :2].max(axis=0)
        return Bounds(x, xmax, y, ymax)

    def neighbors(self, x: float, y: float, maximum: int) -> tuple[np.ndarray, np.ndarray]:
        x, y = finite_number(x, "target x"), finite_number(y, "target y")
        if maximum < 1:
            raise ValueError("Neighbor count must be positive")
        k = min(maximum, len(self.data))
        with np.errstate(over="ignore"):
            target = (np.array([x, y]) - self.origin) / self.scale
        # Extremely distant targets can exceed the scaled tree's numeric range.
        # Direct distances are stable for the accepted coordinate magnitude.
        if k == len(self.data) or not np.all(np.isfinite(target)) or np.max(np.abs(target)) > 1e100:
            distance = np.hypot(self.data[:, 0] - x, self.data[:, 1] - y)
            indices = np.argsort(distance, kind="stable")[:k]
        else:
            _, indices = self.tree.query(target, k=k)
            indices = np.atleast_1d(indices)
        near = self.data[indices]
        return near, np.hypot(near[:, 0] - x, near[:, 1] - y)

    def idw(self, x: float, y: float, power: float = 2.0, maximum: int = 20) -> float:
        if maximum < 1:
            raise ValueError("Neighbor count must be positive")
        if not math.isfinite(power) or power <= 0:
            raise ValueError("IDW power must be positive and finite")
        if (x, y) in self.exact:
            return self.exact[(x, y)]
        near, distances = self.neighbors(x, y, maximum)
        if np.any(distances == 0):
            raise ArithmeticError("Distinct coordinates are indistinguishable at floating-point precision")
        # Weights are bounded in [0, 1] and one is always exactly 1.
        weights = (np.min(distances) / distances) ** power
        prediction = float(np.dot(weights / weights.sum(), near[:, 2]))
        if not math.isfinite(prediction):
            raise ArithmeticError("Non-finite IDW prediction")
        return prediction

    def fit_from_data(self, model_type: str = "spherical", max_lag: float | None = None,
                      n_bins: int = 15, max_pairs: int = 100_000) -> FitResult:
        return fit_variogram(self.data, model_type, max_lag, n_bins, max_pairs, self.seed)

    def ordinary_kriging(self, x: float, y: float, model: VariogramModel,
                         maximum: int = 20, regularization: float = 1e-10) -> tuple[float, float]:
        if maximum < 1:
            raise ValueError("Neighbor count must be positive")
        if not math.isfinite(regularization) or not 0 <= regularization <= 0.01:
            raise ValueError("Regularization must be between 0 and 0.01")
        if (x, y) in self.exact:
            return self.exact[(x, y)], 0.0
        near, distances = self.neighbors(x, y, maximum)
        total = model.total_sill
        if total == 0:
            if not np.all(self.data[:, 2] == self.data[0, 2]):
                raise ValueError("Zero-sill variogram is incompatible with nonconstant observations")
            return float(self.data[0, 2]), 0.0

        dx = near[:, 0, None] - near[None, :, 0]
        dy = near[:, 1, None] - near[None, :, 1]
        pair_distances = np.hypot(dx, dy)
        covariance = 1.0 - variogram_function(pair_distances, model) / total
        cross_covariance = 1.0 - variogram_function(distances, model) / total
        np.fill_diagonal(covariance, 1.0)
        n = len(near)
        system = np.ones((n + 1, n + 1))
        system[:n, :n] = covariance
        system[n, n] = 0.0
        rhs = np.r_[cross_covariance, 1.0]

        attempts = [0.0]
        if regularization:
            attempts.extend(sorted(set(min(0.01, regularization * factor) for factor in (1, 100, 10000))))
        for jitter in attempts:
            candidate = system.copy()
            candidate[:n, :n] += np.eye(n) * jitter
            try:
                solution = np.linalg.solve(candidate, rhs)
            except np.linalg.LinAlgError:
                continue
            weights = solution[:n]
            if (not np.all(np.isfinite(solution)) or np.sum(np.abs(weights)) > 1e6
                    or abs(float(weights.sum()) - 1.0) > 1e-8
                    or np.max(np.abs(candidate @ solution - rhs)) > 1e-7):
                continue
            prediction = float(weights @ near[:, 2])
            # Use the original covariance for prediction variance even if
            # diagonal jitter was necessary to obtain stable weights.
            variance = float(1.0 - 2.0 * weights @ cross_covariance + weights @ covariance @ weights)
            if not math.isfinite(prediction) or not math.isfinite(variance) or variance < -1e-8:
                continue
            variance = max(0.0, variance) * total
            if not math.isfinite(variance):
                continue
            if jitter:
                self.regularized_predictions += 1
                self.max_jitter = max(self.max_jitter, jitter)
            return prediction, variance
        raise ArithmeticError("Unable to solve a stable ordinary kriging system")

    def statistics_summary(self) -> dict:
        values = self.data[:, 2]
        return {"n_points": len(values), "mean": float(np.mean(values)),
                "variance": float(np.var(values)), "std_dev": float(np.std(values)),
                "min": float(np.min(values)), "max": float(np.max(values)), "median": float(np.median(values)),
                "bounds": self.bounds.as_dict()}


class BlockPredictor:
    """Descriptive sample means within blocks, not block kriging."""

    def __init__(self, data: np.ndarray, bounds: Bounds, size: float,
                 empty: str = "missing"):
        if not math.isfinite(size) or size <= 0 or empty not in ("missing", "global", "error"):
            raise ValueError("Invalid block size or empty-block policy")
        self.bounds = bounds
        self.size = size
        self.empty = empty
        # Avoid overflow in ratios for extreme size choices.
        ratios = ((bounds.xmax - bounds.xmin) / size, (bounds.ymax - bounds.ymin) / size)
        if any(not math.isfinite(ratio) or ratio > 1e12 for ratio in ratios):
            raise ValueError("Block size is too small for the grid extent")
        self.nx = max(1, math.ceil(ratios[0]))
        self.ny = max(1, math.ceil(ratios[1]))
        blocks = defaultdict(list)
        for x, y, value in data:
            if bounds.contains(x, y):
                blocks[self.key(x, y)].append(float(value))
        self.means = {key: math.fsum(values) / len(values) for key, values in blocks.items()}
        self.global_mean = float(np.mean(data[:, 2]))
        self.global_mean_fallbacks = 0

    def key(self, x, y):
        return min(int((x - self.bounds.xmin) / self.size), self.nx - 1), min(
            int((y - self.bounds.ymin) / self.size), self.ny - 1)

    def predict(self, x: float, y: float) -> float | None:
        if not self.bounds.contains(x, y):
            return None
        value = self.means.get(self.key(x, y))
        if value is not None:
            return value
        if self.empty == "global":
            self.global_mean_fallbacks += 1
            return self.global_mean
        if self.empty == "error":
            raise ValueError("A requested grid block contains no observations")
        return None


def make_folds(data: np.ndarray, folds: int, seed: int, mode: str = "random",
               block_size: float | None = None) -> tuple[list[np.ndarray], float | None]:
    n = len(data)
    if not 2 <= folds <= n:
        raise ValueError("Fold count must be between 2 and the observation count")
    if mode == "random":
        return list(np.array_split(np.random.default_rng(seed).permutation(n), folds)), None
    if mode != "spatial":
        raise ValueError("Invalid cross-validation mode")
    origin = np.min(data[:, :2], axis=0)
    span = float(np.max(np.ptp(data[:, :2], axis=0)))
    size = block_size if block_size is not None else span / math.ceil(math.sqrt(folds * 2))
    if not math.isfinite(size) or size <= 0 or span / size > 1e12:
        raise ValueError("Invalid spatial validation block size")
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, row in enumerate(data):
        cell = tuple(np.floor((row[:2] - origin) / size).astype(np.int64))
        groups[cell].append(index)
    if len(groups) < folds:
        raise ValueError("Too few populated spatial blocks for requested folds; reduce --cv-block-size or --folds")
    # Keep whole cells together; balance sizes without using observation values.
    cells = sorted(groups)
    random.Random(seed).shuffle(cells)
    cells.sort(key=lambda cell: -len(groups[cell]))
    result: list[list[int]] = [[] for _ in range(folds)]
    for cell in cells:
        smallest = min(range(folds), key=lambda index: (len(result[index]), index))
        result[smallest].extend(groups[cell])
    return [np.asarray(indices, dtype=int) for indices in result], size


def cross_validate(data: np.ndarray, method: str, bounds: Bounds, *, seed: int,
                   folds: int, mode: str, cv_block_size: float | None,
                   maximum: int, power: float, model_type: str, max_lag: float | None,
                   bins: int, max_pairs: int, regularization: float,
                   block_size: float, empty: str) -> dict:
    partitions, actual_block = make_folds(data, folds, seed, mode, cv_block_size)
    observed, predicted = [], []
    missing = 0
    diagnostics = []
    all_indices = np.arange(len(data))
    for number, test in enumerate(partitions, 1):
        train = data[np.setdiff1d(all_indices, test)]
        geo = SimpleGeostat(train, seed + number)
        fitted = None
        block = None
        if method == "kriging":
            try:
                fitted = geo.fit_from_data(model_type, max_lag, bins, max_pairs)
            except (ValueError, ArithmeticError) as error:
                raise ValueError(f"Unable to fit training-fold variogram (fold {number}): {error}") from error
        elif method == "block":
            block = BlockPredictor(geo.data, bounds, block_size, empty)
        fold_missing = 0
        for x, y, value in data[test]:
            if method == "idw":
                estimate = geo.idw(x, y, power, maximum)
            elif method == "kriging":
                estimate, _ = geo.ordinary_kriging(x, y, fitted.model, maximum, regularization)
            else:
                estimate = block.predict(x, y)
            if estimate is None:
                missing += 1
                fold_missing += 1
            else:
                observed.append(value)
                predicted.append(estimate)
        diagnostics.append({"fold": number, "training_points": len(train), "test_points": len(test),
                            "missing_predictions": fold_missing,
                            "regularized_predictions": geo.regularized_predictions,
                            "max_jitter": geo.max_jitter,
                            "global_mean_fallbacks": block.global_mean_fallbacks if block else 0,
                            "variogram": fitted.as_dict() if fitted is not None else None})
    return {**calculate_metrics(observed, predicted), "mode": mode, "folds": folds,
            "cv_block_size": actual_block, "tested": len(data), "missing": missing,
            "coverage": (len(data) - missing) / len(data),
            "global_mean_fallbacks": sum(item["global_mean_fallbacks"] for item in diagnostics),
            "fold_details": diagnostics}


def create_synthetic_data(count: int, seed: int, noise: float = 0.1) -> list[DataPoint]:
    if count < 3 or not math.isfinite(noise) or not 0 <= noise <= MAX_MAGNITUDE:
        raise ValueError("Invalid synthetic data settings")
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, count)
    y = rng.uniform(0, 100, count)
    values = np.sin(x / 20) * np.cos(y / 20) + rng.normal(0, noise, count)
    return [DataPoint(px, py, value) for px, py, value in zip(x, y, values)]
