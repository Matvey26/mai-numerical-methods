"""Эксперимент курсовой. Запуск из корня: python labs/coursework_experiment.py."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nm.approximation.wavelets import (
    inverse_wavelet_transform, retain_coefficients, wavelet_transform,
)


SIGNALS = {
    "smooth": "Гладкая", "step": "Ступенчатая", "mixed": "Смешанная",
}
WAVELETS = {"haar": "Хаар", "db2": "Добеши db2"}
STRATEGIES = {"coarse": "По масштабу", "largest": "По модулю"}


def sample_function(name, x):
    smooth = np.sin(2*np.pi*x) + 0.5*np.cos(6*np.pi*x)
    step = ((x >= 0.2) & (x < 0.65)).astype(float)
    if name == "smooth":
        return smooth
    if name == "step":
        return step
    if name == "mixed":
        return smooth + step
    raise ValueError("Неизвестная тестовая функция.")


def experiment(values, counts, wavelets, strategies):
    """Для каждого K вернуть восстановленные отсчёты и ошибки на той же сетке."""
    rows = []
    for wavelet in wavelets:
        coefficients = wavelet_transform(values, wavelet)
        for strategy in strategies:
            for count in counts:
                retained = retain_coefficients(coefficients, count, strategy)
                approximation = inverse_wavelet_transform(retained, wavelet)
                error = values - approximation
                rows.append(dict(wavelet=wavelet, strategy=strategy, K=count,
                                 fraction=count/len(values), rmse=np.sqrt(np.mean(error**2)),
                                 max_error=np.max(np.abs(error)), approximation=approximation))
    return rows


def write_results(size, stream):
    x = np.arange(size) / size
    fields = ["signal", "N", "wavelet", "strategy", "K", "fraction", "rmse", "max_error"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    counts = [2**level for level in range(size.bit_length())]
    for signal in SIGNALS:
        values = sample_function(signal, x)
        for row in experiment(values, counts, WAVELETS, STRATEGIES):
            writer.writerow(dict(signal=signal, N=size, **row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Таблица ошибок вейвлет-аппроксимации")
    parser.add_argument("--size", type=int, default=1024, help="Число узлов, степень двойки")
    parser.add_argument("--output", type=Path, help="Путь для сохранения CSV (по умолчанию stdout)")
    args = parser.parse_args()
    if args.size < 2 or args.size & (args.size - 1):
        parser.error("Число узлов должно быть степенью двойки, N >= 2.")
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as output:
            write_results(args.size, output)
    else:
        write_results(args.size, sys.stdout)
