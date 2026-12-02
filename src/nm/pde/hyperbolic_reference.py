"""Аналитическое решение варианта 8 при u + u_x = 0 на обеих границах."""

import numpy as np


# После замены u = exp(-x-t) v получаем v_tt = v_xx - 3v,
# v_x = 0 на краях и v_t(x, 0) = 2 sin(x). Ненулевые моды имеют номера 0, 2, 4, ...
_MODES = 2 * np.arange(8193)
_FREQ = np.sqrt(_MODES**2 + 3)
_AMPLITUDE = 8 / (np.pi * (1 - _MODES**2) * _FREQ)
_AMPLITUDE[0] /= 2


def robin_variant_exact(x, t):
    """Сумма ряда на временном слое. Оценка остатка по модулю меньше 3e-9."""
    x = np.asarray(x, dtype=float)
    weights = _AMPLITUDE * np.sin(_FREQ * t)
    if (x.ndim == 1 and x.size >= 3
            and np.array_equal(x, np.linspace(0, np.pi, x.size))):
        # cos(2k*x_i) периодичен по k с периодом числа интервалов.
        n = x.size - 1
        folded = np.bincount((_MODES // 2) % n, weights=weights, minlength=n)
        values = np.fft.fft(folded).real
        values = np.append(values, values[0])
    else:
        values = np.array([np.dot(weights, np.cos(_MODES * node))
                           for node in x.flat]).reshape(x.shape)
    return np.exp(-x-t) * values
