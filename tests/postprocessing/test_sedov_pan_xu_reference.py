"""NumPy-only checks; no three-dimensional Euler simulation is performed."""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/3d/euler/sedov_pan_xu_reference.py"
SPEC = importlib.util.spec_from_file_location("sedov_reference", SCRIPT)
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)


class SedovReferenceTests(unittest.TestCase):
    def test_report_table_three(self):
        # Kamm-Timmes Table 3, Exact columns, tabulated to four decimal places.
        rows = np.array([
            [.9913, .9814, .8388, .9116], [.9773, .9529, .6454, .7992],
            [.9622, .9238, .4984, .7082], [.9342, .8745, .3248, .5929],
            [.9080, .8335, .2275, .5238], [.8747, .7872, .1508, .4674],
            [.8359, .7398, .0968, .4273], [.7950, .6952, .0620, .4021],
            [.7493, .6497, .0379, .3857], [.6788, .5844, .0174, .3732],
            [.5794, .4971, .0052, .3672], [.4560, .3909, .0009, .3656],
            [.3600, .3086, .0001, .3655], [.2960, .2537, .0000, .3655],
            [.2000, .1714, .0000, .3655], [.1040, .0891, .0000, .3655],
        ])
        calculated = np.column_stack(reference.similarity_functions(rows[:, 0]))
        np.testing.assert_allclose(calculated, rows[:, 1:], atol=5.1e-5, rtol=0.0)

    def test_center_and_shock(self):
        f, g, h = reference.similarity_functions(np.array([0.0, 1e-20, 1e-8, 1.0]))
        np.testing.assert_allclose([f[-1], g[-1], h[-1]], 1.0, atol=0.0)
        self.assertEqual(f[0], 0.0)
        self.assertEqual(g[0], 0.0)
        self.assertTrue(np.all(np.isfinite(h)))
        np.testing.assert_allclose(h[:3], .365463078479, atol=1e-12)
        self.assertAlmostEqual(f[1] / 1e-20, 6 / 7, places=12)

    def test_energy_and_swept_mass(self):
        self.assertAlmostEqual(reference.energy_coefficient(64), reference.energy_coefficient(128), places=12)
        # Independent total mass identity for a uniform ambient medium.
        x, w = np.polynomial.legendre.leggauss(96)
        radius = (x + 1) / 2
        f, g, h = reference.similarity_functions(radius)
        self.assertAlmostEqual(float(np.sum(w / 2 * 6 * g * radius**2)), 1 / 3, places=12)
        model = reference.SedovReference()
        self.assertAlmostEqual(model.full_energy, .851072, places=12)
        self.assertAlmostEqual(model.shock_radius, 1.0, places=6)
        self.assertAlmostEqual(model.postshock_pressure, .13333334, places=7)

    def test_similarity_scaling_and_ambient(self):
        first = reference.SedovReference(.5)
        second = reference.SedovReference(1.0)
        self.assertAlmostEqual(first.shock_radius / second.shock_radius, .5**.4, places=13)
        exterior = second.evaluate(np.array([1.1, 1.2]))
        np.testing.assert_array_equal(exterior["density_exact"], 1.0)
        np.testing.assert_array_equal(exterior["pressure_exact"], 0.0)
        np.testing.assert_array_equal(exterior["radial_velocity_exact"], 0.0)

    def test_spherical_euler_similarity_equations(self):
        # Independent differential identities, with velocity/pressure scaled
        # by shock speed, rather than by the downstream jump values.
        s = np.linspace(-40.0, -.001, 120)
        y = np.exp(s)
        logs = reference._log_functions(s)
        radius, f, g, h = (np.exp(value) for value in logs)
        radius_log_derivative = -.4 * y / (y + 6) + 2 / 19 + 173 / 380 * 8 * y / (57 - 8 * y)
        f_log_derivative = y / (y + 6) + radius_log_derivative
        g_log_derivative = 15 / 19 - 865 / 228 * 8 * y / (57 - 8 * y) + 10 / 3 * 5 * y / (12 - 5 * y)
        h_log_derivative = 6 / 5 * y / (y + 6) - 173 / 60 * 8 * y / (57 - 8 * y) + 7 / 3 * 5 * y / (12 - 5 * y)
        density, velocity, pressure = 6 * g, 5 / 6 * f, 5 / 6 * h
        dr_ds = radius * radius_log_derivative
        d_density = density * g_log_derivative / dr_ds
        d_velocity = velocity * f_log_derivative / dr_ds
        d_pressure = pressure * h_log_derivative / dr_ds
        residuals = (
            (velocity - radius) * d_density + density * (d_velocity + 2 * velocity / radius),
            (velocity - radius) * d_velocity - 1.5 * velocity + d_pressure / density,
            (velocity - radius) * d_pressure + 1.4 * pressure * (d_velocity + 2 * velocity / radius) - 3 * pressure,
        )
        for values in residuals:
            np.testing.assert_allclose(values, 0.0, atol=2e-12, rtol=0.0)

    def test_curve_keeps_both_shock_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.csv"
            model = reference.SedovReference()
            reference.write_curve(path, model, 1.2, 25)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            shock = [row for row in rows if row["region"].startswith("shock_")]
            self.assertEqual([row["region"] for row in shock], ["shock_inside", "shock_outside"])
            self.assertEqual(shock[0]["radius"], shock[1]["radius"])
            self.assertEqual(float(shock[0]["density_exact"]), 6.0)
            self.assertEqual(float(shock[1]["density_exact"]), 1.0)

    def test_invalid_inputs(self):
        for time in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                reference.SedovReference(time)
        for radius in (-.1, 1.01, np.nan):
            with self.assertRaises(ValueError):
                reference.similarity_functions(np.array([radius]))
        with self.assertRaises(ValueError):
            reference.SedovReference().evaluate(np.array([0.5]), "wrong")

    def test_mismatched_comparison_time(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            output = Path(directory) / "comparison.csv"
            with source.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time", "r_weighted_mean", "density_mean", "pressure_mean", "radial_velocity_mean"])
                writer.writerow([.5, .2, 1, .1, .1])
            with self.assertRaisesRegex(ValueError, "time"):
                reference.write_comparison(output, source, reference.SedovReference())
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
