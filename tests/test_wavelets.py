"""Численные проверки ортонормальности, периодизации и отбора коэффициентов."""

import unittest

import numpy as np

from nm.approximation.wavelets import (
    inverse_wavelet_transform, retain_coefficients, wavelet_transform,
)


class WaveletTests(unittest.TestCase):
    def test_haar_four_samples(self):
        coefficients = wavelet_transform([4, 2, 0, 2], "haar")
        np.testing.assert_allclose(coefficients, [4, 2, np.sqrt(2), -np.sqrt(2)])
        np.testing.assert_allclose(inverse_wavelet_transform(coefficients), [4, 2, 0, 2],
                                   atol=2e-15)

    def test_periodic_transform_is_orthonormal(self):
        for wavelet in ("haar", "db2"):
            for size in (1, 2, 4, 16):
                with self.subTest(wavelet=wavelet, size=size):
                    identity = np.eye(size)
                    matrix = np.column_stack([wavelet_transform(e, wavelet) for e in identity])
                    np.testing.assert_allclose(matrix.T @ matrix, identity, atol=2e-15)
                    x = np.arange(size, dtype=float)**2 - 2
                    np.testing.assert_allclose(
                        inverse_wavelet_transform(matrix @ x, wavelet), x, atol=1e-12,
                    )

    def test_db2_annihilates_linear_interior(self):
        x = np.arange(32, dtype=float)
        details = wavelet_transform(x, "db2")[16:]
        np.testing.assert_allclose(details[:-1], 0, atol=1e-14)
        self.assertGreater(abs(details[-1]), 1)  # Фильтр пересекает стык периода.

    def test_best_k_error_equals_discarded_energy(self):
        x = np.random.default_rng(15).normal(size=32)
        for wavelet in ("haar", "db2"):
            coefficients = wavelet_transform(x, wavelet)
            for count in (1, 4, 16, 32):
                with self.subTest(wavelet=wavelet, count=count):
                    projected = retain_coefficients(coefficients, count, "coarse")
                    best = retain_coefficients(coefficients, count)
                    self.assertEqual(np.count_nonzero(best), count)
                    self.assertLessEqual(np.linalg.norm(coefficients-best),
                                         np.linalg.norm(coefficients-projected)+1e-14)
                    expected = np.sum(np.sort(coefficients**2)[:len(x)-count])
                    actual = np.sum((x-inverse_wavelet_transform(best, wavelet))**2)
                    self.assertAlmostEqual(actual, expected, places=12)

    def test_haar_scale_cutoff_is_block_average(self):
        x = np.arange(32)**2
        coefficients = wavelet_transform(x)
        approximation = inverse_wavelet_transform(retain_coefficients(coefficients, 8, "coarse"))
        np.testing.assert_allclose(approximation, np.repeat(x.reshape(8, 4).mean(axis=1), 4))

    def test_invalid_grid_and_stable_tie_breaking(self):
        for x in ([1, 2, 3], [1, np.nan], [], [[1, 1], [1, 1]]):
            with self.assertRaises(ValueError):
                wavelet_transform(x)
        with self.assertRaises(ValueError):
            retain_coefficients(np.ones(8), 3, "coarse")
        coeff = np.array([4, -4, 4, -4])
        np.testing.assert_array_equal(retain_coefficients(coeff, 2), [4, -4, 0, 0])


if __name__ == "__main__":
    unittest.main()
