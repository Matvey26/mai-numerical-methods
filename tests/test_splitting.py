"""Проверка варианта 8 и двух разных операторов расщепления."""
import unittest

import numpy as np
from scipy.optimize import brentq

from nm.pde.splitting import solve_splitting


class SplittingTests(unittest.TestCase):
    def test_variant8_quadrature_and_boundaries_on_rectangular_grid(self):
        for method in ("adi", "fractional"):
            with self.subTest(method=method):
                x, y, t, u = solve_splitting(
                    1, 1, lambda x, y, t: -x*y*np.sin(t), lambda x, y: x*y,
                    1, 11, 7, 14, method,
                )
                tau = t[1]
                if method == "adi":
                    increment = -tau*np.sin((t[1:] + t[:-1])/2)
                else:
                    increment = -tau*(np.sin(t[1:]) + np.sin(t[:-1]))/2
                amplitude = np.r_[1., 1+np.cumsum(increment)]
                np.testing.assert_allclose(u, amplitude[:, None, None]*y[None, :, None]*x,
                                           atol=3e-13)
                np.testing.assert_allclose(u[:, :, -1], (3*u[:, :, -1] - 4*u[:, :, -2] +
                                                         u[:, :, -3])/(2*x[1]), atol=1e-12)
                np.testing.assert_allclose(u[:, -1, :], (3*u[:, -1, :] - 4*u[:, -2, :] +
                                                         u[:, -3, :])/(2*y[1]), atol=1e-12)

    def test_decay_of_discrete_eigenmode(self):
        # sin(qx) согласуется с трёхточечной дискретной границей Робина.
        # Сравнение с точным множителем шага проверяет обе прогонки,
        # разные коэффициенты и сохранение моды при возведении в степень.
        def discrete_frequency(n):
            h = 1/n
            def residual(q):
                return ((3-2*h)*np.sin(q) - 4*np.sin(q*(1-h)) + np.sin(q*(1-2*h)))
            return brentq(residual, 4, 5)

        nx, ny, nt = 9, 13, 7
        qx, qy = discrete_frequency(nx), discrete_frequency(ny)
        a, b, final_time = .8, 1.7, .12
        sx = a*4*nx**2*np.sin(qx/(2*nx))**2 * final_time/nt
        sy = b*4*ny**2*np.sin(qy/(2*ny))**2 * final_time/nt
        for method in ("adi", "fractional"):
            with self.subTest(method=method):
                x, y, t, u = solve_splitting(
                    a, b, lambda x, y, t: 0, lambda x, y: np.sin(qx*x)*np.sin(qy*y),
                    final_time, nx, ny, nt, method,
                )
                factor = ((1-sx/2)*(1-sy/2)/((1+sx/2)*(1+sy/2))
                          if method == "adi" else 1/((1+sx)*(1+sy)))
                expected = (factor**np.arange(len(t)))[:, None, None] * u[0]
                np.testing.assert_allclose(u, expected, atol=2e-12)


if __name__ == "__main__":
    unittest.main()
