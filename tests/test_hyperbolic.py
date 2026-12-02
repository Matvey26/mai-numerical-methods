"""Проверки гиперболических схем, запуска и аппроксимаций границ."""
import unittest

import numpy as np

from nm.pde.hyperbolic import solve_hyperbolic
from nm.pde.parabolic import BoundaryCondition
from labs.lab6_streamlit import (
    DEFAULT_CODE, calculate, load_functions, refinement_grids, selected_combinations,
)


class HyperbolicTests(unittest.TestCase):
    def test_variant8_convergence(self):
        for theta in (0, 1):
            for boundary in ("2p1", "3p2", "2p2"):
                for initial_order in (1, 2):
                    with self.subTest(theta=theta, boundary=boundary, initial=initial_order):
                        errors = []
                        for n in (40, 80):
                            x, t, u = solve_hyperbolic(
                                1, 2, -3, 2, lambda x, t: 0, lambda x: 0,
                                lambda x: 2*np.exp(-x)*np.sin(x),
                                BoundaryCondition(1, 0, lambda t: 0),
                                BoundaryCondition(1, 0, lambda t: 0),
                                0, np.pi, 1, n, 2*n, theta, boundary, initial_order,
                            )
                            exact = np.exp(-t[:, None]-x)*np.sin(x)*np.sin(2*t[:, None])
                            errors.append(np.max(np.abs(u-exact)))
                            np.testing.assert_array_equal(u[:, [0, -1]], 0)
                        expected = 2 if theta == 0 and initial_order == 2 else 1
                        self.assertAlmostEqual(np.log2(errors[0]/errors[1]), expected, delta=0.2)

    def test_nonzero_robin_boundaries_and_source(self):
        # u = exp(x+t). Обе границы содержат u и u_x, источник ненулевой.
        for theta in (0, 1):
            for boundary in ("2p1", "3p2", "2p2"):
                with self.subTest(theta=theta, boundary=boundary):
                    errors = []
                    for n in (30, 60):
                        x, t, u = solve_hyperbolic(
                            1, .3, -.4, 2, lambda x, t: 2.1*np.exp(x+t),
                            np.exp, np.exp,
                            BoundaryCondition(2, 1, lambda t: 3*np.exp(t)),
                            BoundaryCondition(1, .4, lambda t: 1.4*np.exp(1+t)),
                            0, 1, .5, n, n, theta, boundary, 2,
                        )
                        errors.append(np.max(np.abs(u-np.exp(x+t[:, None]))))
                    self.assertLess(errors[1], .7*errors[0])
                    self.assertLess(errors[1], .02)

    def test_first_layer_and_single_time_interval(self):
        for order in (1, 2):
            x, _, u = solve_hyperbolic(
                1, .3, -.4, 2, lambda x, t: 2.1*np.exp(x+t), np.exp, np.exp,
                BoundaryCondition(1, 0, lambda t: np.exp(t)),
                BoundaryCondition(1, 0, lambda t: np.exp(1+t)),
                0, 1, .01, 10, 1, 0, "2p2", order,
            )
            if order == 1:
                np.testing.assert_allclose(u[1, 1:-1], 1.01*np.exp(x[1:-1]))
            else:
                np.testing.assert_allclose(u[1, 1:-1], 1.01005*np.exp(x[1:-1]), atol=3e-7)

    def test_invalid_inputs(self):
        for theta, nt, bc in [(0, 1, BoundaryCondition(1, 0, lambda t: 0)),
                              (1, 10, BoundaryCondition(0, 0, lambda t: 0))]:
            with self.assertRaises(ValueError):
                solve_hyperbolic(
                    1, 0, 0, 0, lambda x, t: 0, np.sin, lambda x: 0,
                    bc, BoundaryCondition(1, 0, lambda t: 0), 0, 1, 1, 10, nt, theta,
                )

    def test_robin_variant_reference(self):
        p = dict(a=1, b=2, c=-3, d=2, left=0, right=np.pi, final_time=5,
                 alpha_left=1, beta_left=1, alpha_right=1, beta_right=1)
        exact = load_functions(DEFAULT_CODE, p)["exact"]
        x = np.linspace(0, np.pi, 257)
        np.testing.assert_array_equal(exact(x, 0), 0)
        dt = 1e-6
        np.testing.assert_allclose(exact(x[1:-1], dt)/dt,
                                   2*np.exp(-x[1:-1])*np.sin(x[1:-1]), atol=2e-6)
        t = .7
        transformed = np.exp(x+t)*exact(x, t)
        mean = (transformed[1:-1].sum() + (transformed[0]+transformed[-1])/2)/(x.size-1)
        self.assertAlmostEqual(mean, 4*np.sin(np.sqrt(3)*t)/(np.pi*np.sqrt(3)), places=7)
        np.testing.assert_allclose(exact(x, t)[::10], exact(x[::10], t), atol=1e-14)
        self.assertIsNone(load_functions(DEFAULT_CODE, {**p, "beta_right": 0})["exact"])
        self.assertIsNone(load_functions(DEFAULT_CODE.replace("return 2 *", "return 3 *"), p)["exact"])

    def test_changed_coefficients_hide_reference(self):
        parameters = dict(a=1, b=2, c=-3, d=2, left=0, right=np.pi, final_time=1,
                          alpha_left=1, beta_left=0, alpha_right=1, beta_right=0)
        for name in ("a", "b", "c", "d"):
            changed = {**parameters, name: parameters[name] + 1}
            functions = load_functions(DEFAULT_CODE, changed)
            result = calculate(changed, functions, 20, 100, 2, .4, "При t = T",
                               selected_combinations("Явная (крест)", "Две точки, первый порядок", "Первый порядок"))
            self.assertIsNone(result["exact"])
            self.assertTrue(result["runs"])
            self.assertIsNone(next(iter(result["runs"].values()))["error"])
            self.assertFalse(result["study"]["series"])

    def test_interface_combinations_and_constant_sigma(self):
        parameters = dict(a=1, b=2, c=-3, d=2, left=0, right=np.pi, final_time=1,
                          alpha_left=1, beta_left=0, alpha_right=1, beta_right=0)
        grids = refinement_grids(parameters, 20, 5, .4)
        sigmas = [1/nt**2 / (np.pi/nx)**2 for nx, nt in grids]
        np.testing.assert_allclose(sigmas, sigmas[0], rtol=1e-14)
        self.assertLessEqual(sigmas[0], .4)
        self.assertEqual(grids[-1][1], 2*grids[0][1])
        combinations = selected_combinations("Все", "Все", "Все")
        self.assertEqual(len(combinations), 12)
        result = calculate(parameters, load_functions(DEFAULT_CODE, parameters),
                           20, 1, 2, .4, "При t = T", combinations)
        self.assertEqual(len(result["runs"]), 6)
        self.assertEqual(len(result["failures"]), 6)
        self.assertEqual(len(result["study"]["series"]), 12)


if __name__ == "__main__":
    unittest.main()
