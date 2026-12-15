"""Лабораторная 8. Теплопроводность на единичном квадрате, вариант 8."""

import numpy as np

from ..linalg import thomas_algorithm


def _line_matrix(n, h, r):
    """Коэффициенты I − sL на n−1 внутренних узлах, r = a*s/h²."""
    lower = np.full(n - 1, -r)
    main = np.full(n - 1, 1 + 2*r)
    upper = np.full(n - 1, -r)
    lower[0] = upper[-1] = 0
    # u_N − (3u_N − 4u_{N−1} + u_{N−2})/(2h) = 0.
    # Подставляем выражение для u_N в последнюю внутреннюю строку.
    lower[-1] += r / (3 - 2*h)
    main[-1] -= 4*r / (3 - 2*h)
    return list(zip(lower, main, upper))


def _with_boundaries(interior, hx, hy):
    """Достраиваем нулевые границы Дирихле и две границы Робина."""
    ny, nx = interior.shape
    layer = np.zeros((ny + 2, nx + 2))
    layer[1:-1, 1:-1] = interior
    layer[1:-1, -1] = (4*layer[1:-1, -2] - layer[1:-1, -3]) / (3 - 2*hx)
    # В правом верхнем углу обе формулы дают одно и то же значение
    # (линейные комбинации соседей по разным осям коммутируют).
    layer[-1, :] = (4*layer[-2, :] - layer[-3, :]) / (3 - 2*hy)
    return layer


def solve_splitting(a, b, source, initial, final_time, nx, ny, nt, method="adi"):
    """Вернуть x, y, t, U. Значение U[k,j,i] соответствует (x[i], y[j], t[k]).

    u_t = a*u_xx + b*u_yy + f. При x=0 и y=0 задано u=0,
    при x=1 задано u_x=u, при y=1 задано u_y=u.
    Метод 'adi' соответствует (5.78)–(5.79), 'fractional' — (5.80)–(5.81).
    Функции initial(x,y) и source(x,y,t) принимают координаты NumPy
    с broadcasting. nx, ny, nt — число интервалов по каждой оси.
    """
    if not all(isinstance(n, (int, np.integer)) for n in (nx, ny, nt)):
        raise ValueError("Числа интервалов должны быть целыми.")
    if nx < 3 or ny < 3 or nt < 1:
        raise ValueError("Требуются Nₓ, Nᵧ ≥ 3 и Nₜ ≥ 1.")
    if not np.all(np.isfinite([a, b, final_time])) or min(a, b, final_time) <= 0:
        raise ValueError("Коэффициенты теплопроводности и T должны быть положительными.")
    if method not in ("adi", "fractional"):
        raise ValueError("Выберите метод переменных направлений или дробных шагов.")

    x, y = np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1)
    t = np.linspace(0, final_time, nt + 1)
    hx, hy, tau = 1/nx, 1/ny, final_time/nt
    step = tau/2 if method == "adi" else tau
    rx, ry = a*step/hx**2, b*step/hy**2
    matrix_x = _line_matrix(nx, hx, rx)
    matrix_y = _line_matrix(ny, hy, ry)
    xi, yj = x[None, 1:-1], y[1:-1, None]
    values = np.empty((nt + 1, ny + 1, nx + 1))
    values[0] = initial(x[None, :], y[:, None])
    if not np.all(np.isfinite(values[0])):
        raise ValueError("Начальное условие содержит NaN или бесконечность.")
    for k in range(nt):
        old = values[k]
        if method == "adi":
            forcing = tau/2 * np.asarray(source(xi, yj, (t[k] + t[k+1])/2))
            rhs = old[1:-1, 1:-1] + forcing + ry*np.diff(old[:, 1:-1], n=2, axis=0)
        else:
            rhs = old[1:-1, 1:-1] + tau/2*np.asarray(source(xi, yj, t[k]))
        # Все строки имеют одну матрицу. Векторная правая часть прогонки
        # одновременно продвигает все независимые линии.
        interior = thomas_algorithm(matrix_x, rhs.T, check_diagonal_dominance=False).T
        if method == "adi":
            middle = _with_boundaries(interior, hx, hy)
            rhs = interior + forcing + rx*np.diff(middle[1:-1, :], n=2, axis=1)
        else:
            rhs = interior + tau/2*np.asarray(source(xi, yj, t[k+1]))
        interior = thomas_algorithm(matrix_y, rhs, check_diagonal_dominance=False)
        values[k+1] = _with_boundaries(interior, hx, hy)
        if not np.all(np.isfinite(values[k+1])):
            raise ValueError("Решение содержит NaN или бесконечность, проверьте функции задачи.")
    return x, y, t, values
