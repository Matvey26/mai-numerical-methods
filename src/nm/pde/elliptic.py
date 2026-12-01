"""Лаба 7. Краевая задача Дирихле на прямоугольнике.

u_xx + u_yy + b_x*u_x + b_y*u_y + c*u = f(x, y).
"""

import numpy as np


def solve_elliptic(
    b_x, b_y, c, source, left_value, right_value, bottom_value, top_value,
    length_x, length_y, nx, ny, method="seidel", omega=1.6,
    tolerance=1e-8, max_iterations=50000,
):
    """Вернуть x, y, U[j, i], историю максимальной невязки (с итерации 0).

    nx, ny — числа интервалов. Начальное приближение линейно по x между
    боковыми границами. Для Зейделя и SOR узлы нумеруются по чётности i+j.
    Остановка по абсолютной невязке разностного уравнения в исходном масштабе.
    """
    if not np.isfinite([b_x, b_y, c, length_x, length_y, tolerance]).all():
        raise ValueError("Коэффициенты, длины сторон и допуск должны быть конечными.")
    if min(length_x, length_y, tolerance) <= 0 or min(nx, ny) < 2 or max_iterations < 1:
        raise ValueError("Нужны положительные длины и допуск, Nx, Ny ≥ 2 и хотя бы одна итерация.")
    if method not in ("liebmann", "seidel", "sor"):
        raise ValueError("Неизвестный итерационный метод.")
    if method == "sor" and not 0 < omega < 2:
        raise ValueError("Параметр релаксации должен лежать в интервале (0, 2).")

    x = np.linspace(0, length_x, nx+1)
    y = np.linspace(0, length_y, ny+1)
    hx, hy = length_x/nx, length_y/ny
    west, east = 1/hx**2 - b_x/(2*hx), 1/hx**2 + b_x/(2*hx)
    south, north = 1/hy**2 - b_y/(2*hy), 1/hy**2 + b_y/(2*hy)
    diagonal = 2/hx**2 + 2/hy**2 - c
    if abs(diagonal) < np.finfo(float).eps * (2/hx**2 + 2/hy**2):
        raise ValueError("Нулевой диагональный коэффициент. Измените сетку или уравнение.")

    def sample(function, *args):
        shape = np.broadcast_shapes(*(arg.shape for arg in args))
        values = np.broadcast_to(np.asarray(function(*args), dtype=float), shape)
        if not np.isfinite(values).all():
            raise ValueError("Правая часть или граничное условие содержит NaN или бесконечность.")
        return values

    left, right = sample(left_value, y), sample(right_value, y)
    bottom, top = sample(bottom_value, x), sample(top_value, x)
    if not np.allclose([left[0], right[0], left[-1], right[-1]],
                       [bottom[0], bottom[-1], top[0], top[-1]], rtol=1e-9, atol=1e-12):
        raise ValueError("Значения граничных условий в углах должны совпадать.")
    rhs = sample(source, x[None, 1:-1], y[1:-1, None])
    values = left[:, None] + (right-left)[:, None] * (x/length_x)
    values[:, -1] = right
    values[0], values[-1] = bottom, top
    interior = values[1:-1, 1:-1]

    def residual():
        return (west*values[1:-1, :-2] + east*values[1:-1, 2:]
                + south*values[:-2, 1:-1] + north*values[2:, 1:-1]
                - diagonal*interior - rhs)

    remainder = residual()
    history = [float(np.max(np.abs(remainder)))]
    # У узлов одного цвета нет общих рёбер. Все они обновляются одновременно.
    # Второй цвет использует уже обновлённые значения первого.
    black = np.indices(interior.shape).sum(axis=0) % 2 == 1
    red = ~black
    weight = omega if method == "sor" else 1.0
    for _ in range(max_iterations):
        if history[-1] <= tolerance:
            break
        if method == "liebmann":
            interior += remainder/diagonal
        else:
            interior[red] += weight/diagonal * remainder[red]
            interior[black] += weight/diagonal * residual()[black]
        remainder = residual()
        norm = float(np.max(np.abs(remainder)))
        if not np.isfinite(norm):
            raise ArithmeticError("Итерации расходятся. Проверьте уравнение, сетку и релаксацию.")
        history.append(norm)
    if history[-1] > tolerance:
        raise ArithmeticError(f"Допуск не достигнут за {max_iterations} итераций. "
                              f"Последняя невязка {history[-1]:.3g}.")
    return x, y, values, np.array(history)
