"""Numerical and CLI regression tests using only synthetic observations."""
import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import geostat as g
import main

POINTS = [(0, 0, 1), (10, 0, 3), (0, 10, 5), (10, 10, 7)]
CSV = "x,y,value\n0,0,1\n10,0,3\n0,10,5\n10,10,7\n"


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.geo = g.SimpleGeostat(POINTS)

    def test_numeric_input_validation(self):
        for value in (float("nan"), float("inf"), 1e200):
            with self.subTest(value=value), self.assertRaises(ValueError):
                g.DataPoint(1, 2, value)

    def test_idw_known_midpoint_and_exact(self):
        self.assertAlmostEqual(self.geo.idw(5, 5), 4.0)
        self.assertEqual(self.geo.idw(10, 10), 7.0)
        self.assertEqual(self.geo.idw(0.1, 0.1, maximum=1), 1.0)

    def test_aggregate_duplicate_coordinates(self):
        geo = g.SimpleGeostat(POINTS + [(0, 0, 3)])
        self.assertEqual(geo.duplicates, 1)
        self.assertEqual(geo.idw(0, 0), 2.0)
        self.assertEqual(len(geo.data), 4)

    def test_idw_extreme_power_stable(self):
        self.assertTrue(math.isfinite(self.geo.idw(0.1, 0.1, 1000)))

    def test_nonfinite_target(self):
        with self.assertRaises(ValueError):
            self.geo.idw(float("nan"), 1)

    def test_variogram_shapes_at_zero_and_range(self):
        for kind in g.MODELS:
            model = g.VariogramModel(0.2, 0.8, 10.0, kind)
            values = g.variogram_function([0, 10, 1000], model)
            self.assertEqual(values[0], 0)
            self.assertAlmostEqual(values[2], 1)
            expected = 1 if kind == "spherical" else 0.2 + 0.8 * (1 - math.exp(-3))
            self.assertAlmostEqual(values[1], expected)

    def test_kriging_known_two_point_variance(self):
        geo = g.SimpleGeostat([(0, 0, 1), (2, 0, 3)])
        model = g.VariogramModel(0, 1, 2)
        value, variance = geo.ordinary_kriging(1, 0, model)
        self.assertAlmostEqual(value, 2.0)
        self.assertAlmostEqual(variance, 0.875)
        self.assertEqual(geo.ordinary_kriging(0, 0, model), (1.0, 0.0))

    def test_kriging_one_neighbor_variance(self):
        model = g.VariogramModel(0, 1, 20)
        value, variance = self.geo.ordinary_kriging(0.1, 0, model, maximum=1)
        self.assertEqual(value, 1.0)
        self.assertAlmostEqual(variance, 2 * g.variogram_function(0.1, model))

    def test_zero_sill_constant_data(self):
        geo = g.SimpleGeostat([(0, 0, 3), (2, 0, 3), (0, 2, 3)])
        fit = geo.fit_from_data()
        self.assertEqual(fit.status, "constant")
        self.assertEqual(geo.ordinary_kriging(1, 1, fit.model), (3.0, 0.0))
        with self.assertRaises(ValueError):
            self.geo.ordinary_kriging(1, 1, fit.model)

    def test_regularization_is_reported(self):
        model = g.VariogramModel(0, 1, 20)
        original = np.linalg.solve
        calls = 0

        def simulate(system, rhs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise np.linalg.LinAlgError("test")
            return original(system, rhs)

        with patch.object(g.np.linalg, "solve", simulate):
            value, variance = self.geo.ordinary_kriging(5, 5, model)
        self.assertAlmostEqual(value, 4)
        self.assertGreaterEqual(variance, 0)
        self.assertEqual(self.geo.regularized_predictions, 1)
        self.assertGreater(self.geo.max_jitter, 0)

    def test_metrics_and_constant_r2(self):
        val = g.calculate_metrics([1, 2, 3], [2, 2, 2])
        self.assertAlmostEqual(val["mae"], 2/3)
        self.assertEqual(val["r2"], 0)
        self.assertEqual(val["bias"], 0)
        self.assertIsNone(g.calculate_metrics([1, 1], [1, 1])["r2"])
        self.assertEqual(g.calculate_metrics([], [])["count"], 0)
        with self.assertRaises(ValueError):
            g.calculate_metrics([1], [float("nan")])

    def test_grid_size_and_degenerate_axis(self):
        bounds = g.Bounds(0, 10, 5, 5)
        self.assertEqual(bounds.size(4), 5)
        coordinates = list(bounds.coordinates(4))
        self.assertEqual(coordinates[0], (0, 5))
        self.assertEqual(coordinates[-1], (10, 5))
        with self.assertRaises(ValueError):
            g.Bounds(10, 0, 0, 10)

    def test_empty_block_policies(self):
        bounds = g.Bounds(0, 10, 0, 10)
        miss = g.BlockPredictor(self.geo.data, bounds, 2)
        self.assertIsNone(miss.predict(5, 5))
        self.assertEqual(miss.predict(10, 10), 7)
        fallback = g.BlockPredictor(self.geo.data, bounds, 2, "global")
        self.assertEqual(fallback.predict(5, 5), 4)
        self.assertEqual(fallback.global_mean_fallbacks, 1)
        with self.assertRaises(ValueError):
            g.BlockPredictor(self.geo.data, bounds, 2, "error").predict(5, 5)


class VariogramTests(unittest.TestCase):
    def test_all_pairs_exact(self):
        first, second, total = g.sample_pairs(5, 100, 42)
        self.assertEqual(total, 10)
        self.assertEqual(list(zip(first, second)), [(i, j) for i in range(5) for j in range(i+1, 5)])

    def test_bounded_sampling_and_reproducibility(self):
        a, b, total = g.sample_pairs(100_000, 500, 7)
        self.assertEqual(total, 4_999_950_000)
        self.assertEqual(len(a), 500)
        self.assertEqual(len(set(zip(a, b))), 500)
        self.assertTrue(np.all(a < b))
        a2, b2, _ = g.sample_pairs(100_000, 500, 7)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)

    def test_two_point_empirical_variogram(self):
        data = np.array([(0, 0, 1), (2, 0, 3)], dtype=float)
        result = g.experimental_variogram(data, 2, 3, 10, 42)
        np.testing.assert_allclose(result.lags, [2])
        np.testing.assert_allclose(result.semivariance, [2])
        np.testing.assert_array_equal(result.counts, [1])

    def test_lag_filter_counts_and_sampling(self):
        data = np.array(POINTS, dtype=float)
        result = g.experimental_variogram(data, 10, 3, 100, 42)
        self.assertEqual(result.possible_pairs, 6)
        self.assertEqual(result.evaluated_pairs, 6)
        self.assertEqual(result.eligible_pairs, 4)
        self.assertEqual(result.counts.sum(), 4)
        small = g.experimental_variogram(data, 20, 3, 2, 42)
        self.assertEqual(small.evaluated_pairs, 2)
        self.assertEqual(small.eligible_pairs, 2)

    def test_fit_all_models(self):
        geo = g.SimpleGeostat(g.create_synthetic_data(80, 42))
        for kind in g.MODELS:
            with self.subTest(kind=kind):
                fit = geo.fit_from_data(kind)
                self.assertEqual(fit.status, "converged")
                self.assertGreater(fit.model.range_param, 0)
                self.assertTrue(math.isfinite(fit.weighted_rmse))
                self.assertEqual(fit.model.model_type, kind)

    def test_empty_bins_rejected(self):
        geo = g.SimpleGeostat(POINTS)
        with self.assertRaisesRegex(ValueError, "populated lag bins"):
            geo.fit_from_data(max_lag=0.01)

    def test_optimizer_failure_not_silently_substituted(self):
        geo = g.SimpleGeostat(g.create_synthetic_data(60, 42))
        from types import SimpleNamespace
        with patch.object(g, "least_squares", return_value=SimpleNamespace(success=False)):
            with self.assertRaisesRegex(ValueError, "did not converge"):
                geo.fit_from_data()


class ValidationTests(unittest.TestCase):
    def options(self):
        return dict(seed=42, folds=3, mode="random", cv_block_size=None, maximum=10,
                    power=2, model_type="spherical", max_lag=40, bins=8,
                    max_pairs=500, regularization=1e-10, block_size=10, empty="missing")

    def test_spatial_cells_never_split(self):
        data = g.SimpleGeostat(g.create_synthetic_data(100, 42)).data
        folds, size = g.make_folds(data, 5, 42, "spatial", 20)
        origin = data[:, :2].min(axis=0)
        cells = {}
        for fold, indices in enumerate(folds):
            for index in indices:
                cell = tuple(np.floor((data[index, :2] - origin) / size).astype(int))
                self.assertEqual(cells.setdefault(cell, fold), fold)
        self.assertEqual(sum(map(len, folds)), len(data))

    def test_random_folds_reproducible(self):
        data = g.SimpleGeostat(g.create_synthetic_data(30, 42)).data
        first, _ = g.make_folds(data, 5, 42)
        second, _ = g.make_folds(data, 5, 42)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_cv_idw_coverage(self):
        geo = g.SimpleGeostat(g.create_synthetic_data(60, 42))
        options = self.options()
        options.update(mode="spatial", cv_block_size=20)
        result = g.cross_validate(geo.data, "idw", geo.bounds, **options)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["count"], 60)
        self.assertEqual(result["cv_block_size"], 20)

    def test_cv_refits_with_user_settings(self):
        geo = g.SimpleGeostat(g.create_synthetic_data(60, 42))
        options = self.options()
        observed = []
        original = g.SimpleGeostat.fit_from_data

        def spy(self, *args):
            observed.append((len(self.data), args))
            return original(self, *args)

        with patch.object(g.SimpleGeostat, "fit_from_data", spy):
            result = g.cross_validate(geo.data, "kriging", geo.bounds, **options)
        self.assertEqual(len(observed), 3)
        for count, args in observed:
            self.assertEqual(count, 40)
            self.assertEqual(args, ("spherical", 40, 8, 500))
        self.assertEqual(result["count"], 60)

    def test_block_cv_missing_coverage(self):
        geo = g.SimpleGeostat(POINTS)
        options = self.options()
        options.update(folds=2, block_size=2)
        result = g.cross_validate(geo.data, "block", geo.bounds, **options)
        self.assertEqual(result["coverage"], 0)
        self.assertEqual(result["missing"], 4)
        self.assertIsNone(result["rmse"])


class CLITests(unittest.TestCase):
    def call(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main.main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_explicit_synthetic_required(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main.parse_arguments([])
        self.assertEqual(error.exception.code, 2)

    def test_synthetic_provenance_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory)/"out.csv")
            report_path = str(Path(directory)/"report.json")
            code, stdout, stderr = self.call("--synthetic-points", "30", "--resolution", "3",
                                              "--output", output, "--report", report_path, "--json")
            self.assertEqual(code, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["source"]["kind"], "synthetic")
            self.assertEqual(report["predictions_written"], 16)
            self.assertEqual(json.loads(Path(report_path).read_text()), report)
            with open(output, newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 16)

    def test_csv_provenance_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.csv", Path(directory)/"out.csv"
            source.write_text(CSV + "0,0,3\nbad,row\n")
            code, stdout, stderr = self.call("--input", str(source), "--output", str(output),
                                              "--resolution", "2", "--json")
            self.assertEqual(code, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["source"]["kind"], "csv")
            self.assertEqual(report["duplicates_merged"], 1)
            self.assertEqual(report["skipped_rows"], 1)

    def test_input_overwrite_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/"input.csv"
            source.write_text(CSV)
            code, _, _ = self.call("--input", str(source), "--output", str(source))
            self.assertEqual(code, 1)
            self.assertEqual(source.read_text(), CSV)

    def test_block_missing_exports_blank(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.csv", Path(directory)/"out.csv"
            source.write_text(CSV)
            code, stdout, stderr = self.call("--input", str(source), "--output", str(output),
                                              "--method", "block", "--block-size", "2",
                                              "--resolution", "2", "--json")
            self.assertEqual(code, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["missing_predictions"], 5)
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(row["predicted"] == "" for row in rows), 5)

    def test_error_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.csv", Path(directory)/"out.csv"
            source.write_text(CSV)
            output.write_text("KEEP")
            code, _, _ = self.call("--input", str(source), "--output", str(output),
                                     "--method", "block", "--block-size", "2",
                                     "--empty-block", "error", "--resolution", "2")
            self.assertEqual(code, 1)
            self.assertEqual(output.read_text(), "KEEP")
            self.assertEqual(len(list(Path(directory).glob("*.tmp"))), 0)

    def test_grid_budget_refuses_before_write(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"out.csv"
            code, _, _ = self.call("--synthetic", "--output", str(output),
                                     "--resolution", "30", "--max-grid-points", "100")
            self.assertEqual(code, 1)
            self.assertFalse(output.exists())

    def test_strict_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.csv", Path(directory)/"out.csv"
            source.write_text(CSV + "bad,row\n")
            code, _, _ = self.call("--input", str(source), "--output", str(output), "--strict-csv")
            self.assertEqual(code, 1)
            self.assertFalse(output.exists())

    def test_kriging_grid_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"out.csv"
            code, stdout, stderr = self.call("--synthetic-points", "60", "--method", "kriging",
                                              "--max-lag", "40", "--bins", "8", "--validate",
                                              "--resolution", "3", "--output", str(output), "--json")
            self.assertEqual(code, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["validation"]["count"], 60)
            self.assertEqual(report["variogram"]["fit_status"], "converged")
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertTrue(all(float(row["variance"]) >= 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
