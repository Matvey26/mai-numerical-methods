"""Вариант 8, центральные разности и сходимость итераций лабораторной 7."""

import unittest

import numpy as np

from labs.lab7_streamlit import DEFAULT_CODE, METHODS, calculate, load_functions, refinement_grids
from nm.pde.elliptic import solve_elliptic


class EllipticTests(unittest.TestCase):
    def test_variant8_accuracy_and_iteration_counts(self):
        parameters = dict(b_x=2, b_y=0, c=3, length_x=np.pi/2, length_y=np.pi/2,
                          tolerance=1e-8, max_iterations=10000, omega=1.7)
        runs = calculate(parameters, load_functions(DEFAULT_CODE, parameters),
                         [(12, 12), (24, 24)], METHODS, "Обе координаты")
        self.assertFalse(runs["failures"])
        counts = {}
        for name in METHODS:
            first, second = [row for row in runs["rows"] if row["Метод"] == name]
            self.assertLess(second["E"], 7e-5)
            self.assertAlmostEqual(second["p"], 2.0, delta=.05)
            self.assertLessEqual(second["Невязка"], parameters["tolerance"])
            counts[name] = second["Итерации"]
        self.assertLess(counts["Верхняя релаксация"], counts["Зейдель"])
        self.assertLess(counts["Зейдель"], counts["Либман"])

    def test_rectangular_grid_with_nonzero_source(self):
        # Центральные разности точны для квадратичной функции. Проверяем
        # оба направления переноса, разные h и знаки в правой части.
        exact = lambda x, y: x*x + x*y - 2*y*y
        source = lambda x, y: -2 + .7*(2*x+y) - .9*(x-4*y) - exact(x, y)
        for method in METHODS.values():
            with self.subTest(method=method):
                x, y, u, history = solve_elliptic(
                    .7, -.9, -1, source, lambda y: exact(0, y), lambda y: exact(2, y),
                    lambda x: exact(x, 0), lambda x: exact(x, 1), 2, 1, 11, 8,
                    method, tolerance=1e-9,
                )
                np.testing.assert_allclose(u, exact(x[None, :], y[:, None]), atol=1e-9)
                self.assertLessEqual(history[-1], 1e-9)

    def test_zero_residual_and_iteration_limit(self):
        zero = lambda *args: 0
        for method in METHODS.values():
            _, _, u, history = solve_elliptic(
                0, 0, 0, zero, zero, zero, zero, zero, 1, 1, 2, 2, method,
            )
            np.testing.assert_array_equal(u, 0)
            np.testing.assert_array_equal(history, [0])
        with self.assertRaisesRegex(ArithmeticError, "Допуск"):
            solve_elliptic(0, 0, 0, lambda x, y: 1, zero, zero, zero, zero,
                           1, 1, 10, 10, max_iterations=1)

    def test_independent_spatial_steps(self):
        self.assertEqual(refinement_grids(8, 12, 3, "Только x"), [(8, 12), (12, 12), (16, 12)])
        self.assertEqual(refinement_grids(8, 12, 3, "Только y"), [(8, 12), (8, 18), (8, 24)])


if __name__ == "__main__":
    unittest.main()
