"""Проверки сеток, функций и сходимости Streamlit-интерфейса."""
from importlib.util import find_spec
import unittest

import numpy as np

from labs.lab5_streamlit import (
    DEFAULT_CODE, calculate, convergence, evaluate, load_functions,
    refinement_grids, selected_combinations,
)
from labs import lab8_streamlit as lab8


class InterfaceCalculationsTests(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            a=1.0, b=0.0, c=-1.0, left=0.0, right=np.pi / 2,
            final_time=0.1, alpha_left=0.0, beta_left=1.0,
            alpha_right=1.0, beta_right=0.0, theta=0.5, boundary_order="2p2",
        )

    def test_constant_sigma_and_final_time(self):
        grids = refinement_grids(self.parameters, 12, 4, sigma=0.37)
        sigmas = [self.parameters["a"] * (0.1 / nt) / ((np.pi / 2) / nx)**2
                  for nx, nt in grids]
        np.testing.assert_allclose(sigmas, sigmas[0], rtol=1e-14)
        self.assertLessEqual(sigmas[0], 0.37)
        self.assertEqual([nx for nx, _ in grids], [12, 16, 20, 24])
        self.assertEqual(grids[-1][1], grids[0][1] * 4)

    def test_five_pairs_do_not_expand_refinement_range(self):
        parameters = {**self.parameters, "final_time": 2.0}
        grids = refinement_grids(parameters, 20, 5, sigma=0.4)
        self.assertEqual(grids, [(20, 816), (25, 1275), (30, 1836),
                                 (35, 2499), (40, 3264)])
        self.assertLess(max((nx+1)*(nt+1) for nx, nt in grids), 150_000)

    def test_scalar_functions_and_validation(self):
        functions = load_functions(DEFAULT_CODE, self.parameters)
        np.testing.assert_array_equal(evaluate(functions["source"], np.arange(4), 0.1), np.zeros(4))
        with self.assertRaises(ValueError):
            evaluate(lambda x: np.nan, np.arange(4))
        with self.assertRaises(ValueError):
            load_functions("initial = 1", self.parameters)

    def test_variant8_reference_uses_equation_coefficients(self):
        parameters = {**self.parameters, "a": 2.0, "c": -0.5}
        functions = load_functions(DEFAULT_CODE, parameters)
        time = 0.2
        amplitude = np.exp(-2.5*time)
        x = np.array([0.0, np.pi/4, np.pi/2])
        np.testing.assert_allclose(functions["exact"](x, time), amplitude*np.sin(x))
        self.assertAlmostEqual(functions["left_value"](time), amplitude)
        self.assertAlmostEqual(functions["right_value"](time), amplitude)

    def test_second_order_convergence(self):
        functions = load_functions(DEFAULT_CODE, self.parameters)
        for sigma in (0.2, 0.4):
            with self.subTest(sigma=sigma):
                grids = refinement_grids(self.parameters, 12, 3, sigma)
                rows = convergence(self.parameters, functions, grids, "При t = T")
                self.assertTrue(all(row["E"] > 0 for row in rows))
                for row in rows[1:]:
                    self.assertAlmostEqual(row["p"], 2.0, delta=0.15)

    def test_all_combinations_and_independent_failures(self):
        combinations = selected_combinations("Все", "Все")
        self.assertEqual(len(combinations), 9)
        self.assertEqual(len(selected_combinations("Неявная", "Три точки, второй порядок")), 1)
        functions = load_functions(DEFAULT_CODE, self.parameters)
        result = calculate(self.parameters, functions, 20, 1, 2, 0.4,
                           "При t = T", combinations)
        # Неустойчивая явная схема не мешает рассчитать остальные сочетания.
        self.assertEqual(len(result["failures"]), 3)
        self.assertEqual(len(result["runs"]), 6)
        self.assertTrue(all(name.startswith("Явная") for name in result["failures"]))
        self.assertEqual(len(result["study"]["series"]), 9)


class SplittingInterfaceTests(unittest.TestCase):
    def test_separate_series_refine_only_the_selected_axis(self):
        base = (30, 30, 40)
        grids = lab8.refinement_grids(*base, 4, separate=True)
        self.assertEqual(len({series[0] for series in grids.values()}), 3)
        for name, axis in lab8.AXES.items():
            series = np.array(grids[name])
            self.assertEqual(len(series), 4)
            self.assertTrue(np.all(np.diff(series[:, axis]) > 0))
            self.assertEqual(series[-1, axis], 2*series[0, axis])
            self.assertFalse(np.diff(np.delete(series, axis, axis=1), axis=0).any())
        manual = lab8.refinement_grids(*base, 4)
        self.assertTrue(all(series[0] == base for series in manual.values()))

    def test_variant10_grid_neumann_boundaries_and_convergence(self):
        params = dict(a=1., b=1., final_time=1., variant=10)
        functions = lab8.load_functions(lab8.VARIANT10_CODE, 1., 1.)
        result = lab8.calculate(params, functions, (10, 14, 40),
                                list(lab8.METHODS.values()), 2, "При t = T")
        x, y, t = result["x"], result["y"], result["t"]
        for row in result["rows"]:
            if row["Ось"] in ("hₓ", "hᵧ"):
                intervals = row["Nₓ"] if row["Ось"] == "hₓ" else row["Nᵧ"]
                self.assertAlmostEqual(row["Шаг"] * intervals, np.pi)
        for method, run in result["runs"].items():
            with self.subTest(method=method):
                u = run["u"]
                np.testing.assert_array_equal(u[0], 0.)
                np.testing.assert_array_equal(u[:, 0, :], 0.)
                np.testing.assert_array_equal(u[:, :, 0], 0.)
                for field, h, other in ((u, x[1], y), (u.transpose(0, 2, 1), y[1], x)):
                    derivative = (3*field[:, 1:-1, -1] - 4*field[:, 1:-1, -2]
                                  + field[:, 1:-1, -3])/(2*h)
                    np.testing.assert_allclose(derivative, -np.sin(t[:, None])*np.sin(other[1:-1]),
                                               atol=1e-12)
                *_, error = lab8.solve(params, functions, 20, 28, 160, method)
                self.assertLess(error.max(), .4 * run["error"].max())

    def test_errors_against_exact_solution_on_each_time_grid(self):
        result = lab8.calculate(
            dict(a=1., b=1., final_time=1.), lab8.load_functions(lab8.DEFAULT_CODE, 1., 1.),
            (9, 7, 12), list(lab8.METHODS.values()), 4, "При t = T",
        )
        for method in lab8.METHODS.values():
            rows = [r for r in result["rows"] if r["Метод"] == method and r["Ось"] == "τ"]
            self.assertEqual([r["Nₜ"] for r in rows], [12, 16, 20, 24])
            for row in rows:
                # Максимум ошибки варианта 8 достигается в углу (1, 1).
                t = np.linspace(0, 1, row["Nₜ"] + 1)
                if method == "adi":
                    values = np.sin((t[:-1] + t[1:]) / 2)
                else:
                    values = (np.sin(t[:-1]) + np.sin(t[1:])) / 2
                self.assertAlmostEqual(row["E"], abs(1 - values.mean() - np.cos(1)), delta=1e-12)
            self.assertAlmostEqual(rows[0]["E"] / rows[-1]["E"], 4., delta=.005)

    @unittest.skipUnless(find_spec("plotly"), "Требуется Plotly")
    def test_angle_uses_all_positive_errors_for_selected_axis(self):
        rows = [{"Метод": "adi", "Ось": "τ", "Шаг": h, "E": error}
                for h, error in [(1., 1.), (.1, .1), (.01, .0001), (.001, .000001), (.0001, 0.)]]
        rows.append({"Метод": "adi", "Ось": "hₓ", "Шаг": .01, "E": 10.})
        points, line = lab8.order_figure(rows, "τ").data
        self.assertEqual(len(points.x), 4)
        # Наклоны между соседями равны 1, 3 и 2. По всем точкам получается 2,1.
        self.assertAlmostEqual((line.y[1]-line.y[0]) / (line.x[1]-line.x[0]), 2.1)
        self.assertIn("p≈2.10", points.name)
        self.assertFalse(lab8.order_figure(rows[:1], "τ").layout.updatemenus)
        self.assertFalse(lab8.order_figure(rows[4:], "τ").data)


if __name__ == "__main__":
    unittest.main()
