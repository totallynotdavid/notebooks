"""Run the numerical-methods articles and check their numbers."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from quire import article_namespace

PACKAGE = Path(__file__).resolve().parents[1]


def run_notebook(name: str) -> dict:
    return article_namespace(PACKAGE / f"{name}.md", use_cache=False)


class DifferentiationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = run_notebook("numerical_differentiation")

    def test_truncation_orders(self):
        p = self.defs["slopes"]
        self.assertAlmostEqual(p["forward"], 1.0, delta=0.05)
        self.assertAlmostEqual(p["central"], 2.0, delta=0.05)
        self.assertAlmostEqual(p["3-point forward"], 2.0, delta=0.05)

    def test_measured_minimum_error_matches_the_roundoff_model(self):
        d = self.defs
        for name in ("forward", "central"):
            ratio = d["min_error"][name] / d["model_error"][name]
            self.assertTrue(0.01 < ratio < 10, f"{name}: {ratio}")
            deviation = np.log10(d["best_h"][name] / d["model_h"][name])
            self.assertLess(abs(deviation), 2)

    def test_richardson_raises_the_order(self):
        p = self.defs["richardson_slopes"]
        self.assertAlmostEqual(p["central"], 2.0, delta=0.1)
        self.assertAlmostEqual(p["1 level (order 4)"], 4.0, delta=0.1)
        self.assertAlmostEqual(p["2 levels (order 6)"], 6.0, delta=0.15)

    def test_series_of_differences_with_t_two_is_the_three_point_formula(self):
        d = self.defs
        y = d["f"](1.0 + 0.02 * np.arange(3))
        series = d["forward_series_derivative"](y, 0.02, 2)
        self.assertAlmostEqual(series, d["forward_3"](d["f"], 1.0, 0.02), places=12)


class RootFindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = run_notebook("root_finding")

    def test_observed_orders(self):
        orders = self.defs["orders"]
        self.assertAlmostEqual(np.median(orders["bisection (bound)"]), 1.0, delta=0.01)
        self.assertAlmostEqual(np.median(orders["false position"]), 1.0, delta=0.05)
        self.assertAlmostEqual(np.median(orders["Newton ($x_0=-6$)"]), 2.0, delta=0.1)

    def test_bisection_bound_halves_every_step(self):
        width = self.defs["bisection_widths"][:30]
        np.testing.assert_allclose(width[1:] / width[:-1], 0.5)

    def test_bisection_handles_a_decreasing_function(self):
        midpoints, _ = self.defs["bisection"](lambda x: 2.0 - x, 0.0, 5.0, 40)
        self.assertAlmostEqual(midpoints[-1], 2.0, places=10)

    def test_newton_at_a_double_root_is_linear(self):
        e = self.defs["double_root_error"]["classic Newton"]
        np.testing.assert_allclose(e[1:] / e[:-1], 0.5, atol=0.05)
        self.assertAlmostEqual(e[-1] / e[-2], 0.5, delta=0.002)

    def test_modified_newton_recovers_quadratic_convergence(self):
        e = self.defs["double_root_error"]["Newton with $m=2$"]
        self.assertLess(e[3], 1e-12)


class InterpolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = run_notebook("interpolation")

    def test_lagrange_reproduces_a_polynomial_exactly(self):
        d = self.defs
        x = np.array([-1.0, 0.0, 2.0, 3.0])

        def cubic(t):
            return 2 * t**3 - t + 5

        t = np.linspace(-2, 4, 7)
        np.testing.assert_allclose(d["lagrange"](x, cubic(x), t), cubic(t), atol=1e-10)
        np.testing.assert_allclose(d["newton"](x, cubic(x), t), cubic(t), atol=1e-10)

    def test_lagrange_and_newton_are_the_same_polynomial(self):
        d = self.defs
        t = np.linspace(0.1, 1.3, 50)
        np.testing.assert_allclose(
            d["lagrange"](d["X_N"], d["Y_N"], t),
            d["newton"](d["X_N"], d["Y_N"], t),
            atol=1e-12,
        )

    def test_equispaced_forms_match_divided_differences(self):
        d = self.defs
        x = 150.0 + 10.0 * np.arange(7)
        y = np.array([35.5, 37.8, 43.6, 45.7, 47.3, 50.1, 51.2])
        self.assertAlmostEqual(
            d["newton_forward"](x[0], 10.0, y, 162.0),
            float(d["newton"](x, y, np.array(162.0))),
            places=9,
        )
        self.assertAlmostEqual(
            d["newton_backward"](x[-1], 10.0, y, 162.0),
            float(d["newton"](x, y, np.array(162.0))),
            places=9,
        )

    def test_runge_phenomenon(self):
        e = self.defs["runge_errors"]
        self.assertGreater(e["equispaced"][-1], 100 * e["equispaced"][2])
        self.assertLess(e["Chebyshev"][-1], 0.01 * e["Chebyshev"][0])


class FloatingPointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = run_notebook("floating_point")

    def test_epsilon_loop_finds_the_machine_epsilon(self):
        for dtype in (np.float32, np.float64):
            last, previous = self.defs["epsilon_by_halving"](dtype)
            self.assertEqual(previous, np.finfo(dtype).eps)
            self.assertEqual(last, np.finfo(dtype).eps / 2)

    def test_binary_conversions_round_trip(self):
        d = self.defs
        for n in (0, 1, 2, 255, 12345, 2**40 + 7):
            self.assertEqual(d["to_binary"](n), bin(n)[2:])
            self.assertEqual(d["from_binary"](d["to_binary"](n)), n)

    def test_single_precision_literal_accumulates_in_a_double(self):
        r = self.defs["sum_results"]
        self.assertAlmostEqual(r["2. `float64` + `float32`"], 1.0999999974737875)
        self.assertLess(abs(r["1. `float64` + `float64`"] - 1.1), 1e-11)

    def test_blocked_single_precision_sum_beats_the_serial_one(self):
        r = self.defs["sum_results"]
        series = abs(r["3. all `float32`"] - 1.1)
        blocks = abs(r["4. `float32` in blocks"] - 1.1)
        self.assertLess(blocks, series / 10)


if __name__ == "__main__":
    unittest.main()
