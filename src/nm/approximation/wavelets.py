"""Ортонормальное дискретное вейвлет-преобразование на периодической сетке."""

import numpy as np


def _filters(wavelet):
    if wavelet == "haar":
        low = np.array([1., 1.]) / np.sqrt(2.)
    elif wavelet == "db2":
        root = np.sqrt(3.)
        low = np.array([1 + root, 3 + root, 3 - root, 1 - root]) / (4 * np.sqrt(2.))
    else:
        raise ValueError("Выберите вейвлет haar или db2.")
    high = low[::-1].copy()
    high[1::2] *= -1
    return low, high


def _dyadic_vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or vector.size & (vector.size - 1):
        raise ValueError("Нужен одномерный массив длины N = 2ᵐ.")
    if not np.isfinite(vector).all():
        raise ValueError("Все значения должны быть конечными.")
    return vector


def wavelet_transform(values, wavelet="haar"):
    """Разложить N = 2^m отсчётов в порядке [a_m, d_m, d_(m-1), ..., d_1].

    Периодическое продолжение применяется на каждом уровне. Сглаживающий
    фильтр h даёт новые средние, ортогональный фильтр g — детали.
    """
    coefficients = _dyadic_vector(values).copy()
    low, high = _filters(wavelet)
    size = len(coefficients)
    while size > 1:
        starts = np.arange(0, size, 2)
        samples = coefficients[(starts[:, None] + np.arange(len(low))) % size]
        half = size // 2
        coefficients[:half] = samples @ low
        coefficients[half:size] = samples @ high
        size = half
    return coefficients


def inverse_wavelet_transform(coefficients, wavelet="haar"):
    """Синтез отсчётов транспонированными матрицами анализа каждого уровня."""
    values = _dyadic_vector(coefficients).copy()
    low, high = _filters(wavelet)
    half = 1
    while half < len(values):
        size = 2 * half
        starts = np.arange(0, size, 2)
        averages, details = values[:half], values[half:size]
        restored = np.zeros(size)
        for offset in range(len(low)):
            # Для фиксированного offset все позиции различны. При коротких
            # уровнях разные offset попадают на один узел из-за периодизации.
            restored[(starts + offset) % size] += low[offset] * averages + high[offset] * details
        values[:size] = restored
        half = size
    return values


def retain_coefficients(coefficients, count, strategy="largest"):
    """Оставить K коэффициентов, остальные заменить нулями.

    coarse сохраняет все масштабы до заданного уровня (K — степень двойки).
    largest сохраняет K наибольших модулей, включая в выбор среднее.
    При равенстве модулей выбирается меньший индекс в упакованном массиве.
    """
    coefficients = _dyadic_vector(coefficients)
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= len(coefficients):
        raise ValueError("Число сохраняемых коэффициентов должно быть целым от 1 до N.")
    retained = np.zeros_like(coefficients)
    if strategy == "coarse":
        if count & (count - 1):
            raise ValueError("Для отсечения по масштабу K должно быть степенью двойки.")
        retained[:count] = coefficients[:count]
    elif strategy == "largest":
        indices = np.argsort(-np.abs(coefficients), kind="stable")[:count]
        retained[indices] = coefficients[indices]
    else:
        raise ValueError("Выберите стратегию coarse или largest.")
    return retained
