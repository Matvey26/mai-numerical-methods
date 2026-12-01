"""Проверки сеток, функций и сходимости Streamlit-интерфейса."""
import unittest

import numpy as np

from labs.lab5_streamlit import (
    DEFAULT_CODE, calculate, convergence, evaluate, load_functions,
    refinement_grids, selected_combinations,
)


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


if __name__ == "__main__":
    unittest.main()
