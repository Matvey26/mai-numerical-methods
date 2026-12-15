"""Построить рисунки пояснительной записки по результатам эксперимента."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "labs"))
from coursework_experiment import SIGNALS, STRATEGIES, WAVELETS, experiment, sample_function


def main():
    folder = root / "reports" / "figures"
    folder.mkdir(exist_ok=True)
    x = np.arange(1024)/1024
    colors = {"haar": "#a54b2a", "db2": "#176383"}

    counts = [4, 8, 16, 32, 64, 128, 256]
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.55), sharey=True, layout="constrained")
    for ax, signal in zip(axes, ["smooth", "mixed"]):
        rows = experiment(sample_function(signal, x), counts, WAVELETS, STRATEGIES)
        for wavelet, basis in WAVELETS.items():
            for strategy, rule in STRATEGIES.items():
                errors = [row["rmse"] for row in rows
                          if row["wavelet"] == wavelet and row["strategy"] == strategy]
                style = "--s" if strategy == "coarse" else "-o"
                ax.plot(counts, errors, style, color=colors[wavelet], markersize=3.5,
                        label=f"{basis}, {rule.lower()}")
        ax.set(xlabel="Число коэффициентов K", title=f"{SIGNALS[signal]} функция",
               xscale="log", yscale="log")
        ax.set_xticks(counts, labels=counts)
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Среднеквадратическая ошибка")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.savefig(folder / "coursework_error.pdf")
    plt.close(fig)

    values = sample_function("mixed", x)
    rows = experiment(values, [32], WAVELETS, ["largest"])
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.1), layout="constrained")
    for ax, bounds in zip(axes, [(0, 1), (.175, .23)]):
        ax.plot(x, values, color="black", lw=1.7, label="Исходные отсчёты")
        for row in rows:
            w = row["wavelet"]
            ax.plot(x, row["approximation"], color=colors[w], lw=1.4,
                    linestyle="--" if w == "haar" else "-", label=WAVELETS[w])
        ax.set(xlabel="x", xlim=bounds)
        ax.grid(alpha=.22)
    axes[0].set(ylabel="Значение функции", title="Весь интервал")
    axes[1].set_title("Окрестность скачка")
    axes[1].legend(fontsize=8)
    fig.savefig(folder / "coursework_jump.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
