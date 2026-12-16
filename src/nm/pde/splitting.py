"""Лабораторная 8. Теплопроводность на квадрате, варианты 8 и 10 (μ=1)."""

import numpy as np

from ..linalg import thomas_algorithm


def _line_matrix(n, denominator, r):
    """Коэффициенты I − sL на n−1 внутренних узлах, r = a*s/h²."""
    lower = np.full(n - 1, -r)
    main = np.full(n - 1, 1 + 2*r)
    upper = np.full(n - 1, -r)
    lower[0] = upper[-1] = 0
    # Для u′ = c*u + g имеем (3−2hc)u_N = 4u_{N−1} − u_{N−2} + 2hg.
    # Подставляем выражение для u_N в последнюю внутреннюю строку.
    lower[-1] += r / denominator
    main[-1] -= 4*r / denominator
    return list(zip(lower, main, upper))


def _with_boundaries(interior, dx, dy, offset_x=0., offset_y=0.):
    """Восстановить края после исключения граничных узлов из прогонки."""
    ny, nx = interior.shape
    layer = np.zeros((ny + 2, nx + 2))
    layer[1:-1, 1:-1] = interior
    layer[1:-1, -1] = (4*interior[:, -1] - interior[:, -2])/dx + offset_x
    layer[-1, 1:-1] = (4*interior[-1] - interior[-2])/dy + offset_y
    # В углу g=0 по обеим осям. Усредняем две односторонние оценки.
    layer[-1, -1] = ((4*layer[-1, -2] - layer[-1, -3])/dx
                     + (4*layer[-2, -1] - layer[-3, -1])/dy)/2
    return layer


def solve_splitting(a, b, source, initial, final_time, nx, ny, nt, method="adi", *, variant=8):
    """Вернуть x, y, t, U. Значение U[k,j,i] соответствует (x[i], y[j], t[k]).

    u_t = a*u_xx + b*u_yy + f. При x=0 и y=0 задано u=0,
    Вариант 8: при x=1 задано u_x=u, при y=1 задано u_y=u.
    Вариант 10: u_x(π,y,t)=−sin(y)sin(t), u_y(x,π,t)=−sin(x)sin(t).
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

    if variant not in (8, 10):
        raise ValueError("Поддерживаются варианты 8 и 10.")
    length = np.pi if variant == 10 else 1.
    x, y = np.linspace(0, length, nx + 1), np.linspace(0, length, ny + 1)
    t = np.linspace(0, final_time, nt + 1)
    hx, hy, tau = length/nx, length/ny, final_time/nt
    step = tau/2 if method == "adi" else tau
    rx, ry = a*step/hx**2, b*step/hy**2
    dx, dy = (3., 3.) if variant == 10 else (3 - 2*hx, 3 - 2*hy)
    matrix_x = _line_matrix(nx, dx, rx)
    matrix_y = _line_matrix(ny, dy, ry)
    offset_x = offset_y = stage_x = 0.
    if variant == 10:
        flux_x = -2*hx*np.sin(y[1:-1])/dx
        flux_y = -2*hy*np.sin(x[1:-1])/dy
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
        if variant == 10:
            offset_x = flux_x*np.sin(t[k+1])
            offset_y = flux_y*np.sin(t[k+1])
            # Первая прогонка МПН даёт промежуточный слой, МДШ — полный шаг по x.
            stage_x = flux_x*np.sin((t[k]+t[k+1])/2) if method == "adi" else offset_x
            rhs[:, -1] += rx*stage_x
        # Все строки имеют одну матрицу. Векторная правая часть прогонки
        # одновременно продвигает все независимые линии.
        interior = thomas_algorithm(matrix_x, rhs.T, check_diagonal_dominance=False).T
        if method == "adi":
            middle = _with_boundaries(interior, dx, dy, stage_x)
            rhs = interior + forcing + rx*np.diff(middle[1:-1, :], n=2, axis=1)
        else:
            rhs = interior + tau/2*np.asarray(source(xi, yj, t[k+1]))
        rhs[-1, :] += ry*offset_y
        interior = thomas_algorithm(matrix_y, rhs, check_diagonal_dominance=False)
        values[k+1] = _with_boundaries(interior, dx, dy, offset_x, offset_y)
        if not np.all(np.isfinite(values[k+1])):
            raise ValueError("Решение содержит NaN или бесконечность, проверьте функции задачи.")
    return x, y, t, values
