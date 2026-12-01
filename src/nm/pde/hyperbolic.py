"""Лаба 6: u_tt + d*u_t = a*u_xx + b*u_x + c*u + f(x,t), a > 0.

Границы alpha*u + beta*u_x = g(t), производная вдоль оси x.
Коэффициент a стоит непосредственно перед u_xx, как в лабораторной 5.
"""

import numpy as np

from ..linalg import thomas_algorithm


def solve_hyperbolic(
    a, b, c, d, source, initial, velocity, left_boundary, right_boundary,
    left, right, final_time, nx, nt, theta=0, boundary_order="2p2",
    initial_order=2,
):
    """Вернуть x, t, U с U[k,j] ≈ u(x[j],t[k]).

    theta=0 — явный крест, theta=1 — неявный пространственный оператор
    на новом слое. u_tt и d*u_t аппроксимируются центральными разностями.
    initial_order=1/2 задаёт порядок аппроксимации начальной скорости.
    Производные initial для второго порядка вычисляются по сетке.
    """
    if not np.all(np.isfinite([a, b, c, d, left, right, final_time])):
        raise ValueError("Коэффициенты и размеры области должны быть конечными.")
    if a <= 0 or right <= left or final_time <= 0 or nx < 3 or nt < 1:
        raise ValueError("Нужны a > 0, корректный отрезок, T > 0, nx >= 3, nt >= 1.")
    if theta not in (0, 1) or boundary_order not in ("2p1", "3p2", "2p2"):
        raise ValueError("Неизвестная схема или аппроксимация границ.")
    if initial_order not in (1, 2):
        raise ValueError("Порядок начального условия должен быть 1 или 2.")
    for bc in (left_boundary, right_boundary):
        if not np.all(np.isfinite([bc.alpha, bc.beta])) or bc.alpha == bc.beta == 0:
            raise ValueError("Нужны конечные α, β, хотя бы один из которых ненулевой.")

    x = np.linspace(left, right, nx + 1)
    t = np.linspace(0, final_time, nt + 1)
    h, tau = x[1] - x[0], t[1] - t[0]
    minus = a / h**2 - b / (2*h)
    center = c - 2*a / h**2
    plus = a / h**2 + b / (2*h)
    mass = 1 + d*tau/2
    if abs(mass) < 1e-14:
        raise ArithmeticError("Вырожденный временной шаг: 1 + d*τ/2 = 0.")
    # Для b=c=d=0 это условие Куранта a*τ²/h² <= 1.
    # Реакцию учитываем в верхней частоте пространственного оператора.
    if theta == 0 and tau**2 * (4*a/h**2 + max(0, -c)) > 4 + 1e-14:
        raise ValueError("Явная схема: уменьшите τ (нарушено условие Куранта с учётом c).")

    def evaluate(function, *args):
        shape = np.broadcast_shapes(*(np.shape(arg) for arg in args))
        result = np.broadcast_to(np.asarray(function(*args), dtype=float), shape)
        if not np.all(np.isfinite(result)):
            raise ValueError("Функция вернула NaN или бесконечность.")
        return result

    values = np.empty((nt + 1, nx + 1))
    values[0] = evaluate(initial, x)
    speed = evaluate(velocity, x)
    first = values[0] + tau*speed
    if initial_order == 2:
        # Внутри — центральные разности, на концах — односторонние O(h²).
        derivative = np.gradient(values[0], h, edge_order=2)
        second = np.empty(nx + 1)
        second[1:-1] = (values[0, :-2] - 2*values[0, 1:-1] + values[0, 2:])/h**2
        second[0] = (2*values[0, 0] - 5*values[0, 1] + 4*values[0, 2] - values[0, 3])/h**2
        second[-1] = (2*values[0, -1] - 5*values[0, -2] + 4*values[0, -3] - values[0, -4])/h**2
        first += tau**2/2 * (a*second + b*derivative + c*values[0]
                             + evaluate(source, x, 0) - d*speed)
    values[1] = first

    # На первом слое 2p2 берётся из разложения Тейлора с исходным PDE.
    # Статические 2p1/3p2 сразу согласуются с граничным условием при t=τ.
    for side, bc in ((0, left_boundary), (-1, right_boundary)):
        if bc.beta == 0:
            values[1, side] = evaluate(bc.value, tau) / bc.alpha
        elif boundary_order != "2p2":
            sign = -1 if side == 0 else 1
            factor = 1 if boundary_order == "2p1" else 1.5
            diagonal = bc.alpha + sign*factor*bc.beta/h
            if abs(diagonal) < 1e-14:
                raise ArithmeticError("Граничная формула вырождена на выбранной сетке.")
            j, jj = (1, 2) if side == 0 else (-2, -3)
            adjacent = -sign*(1 if boundary_order == "2p1" else 2)*bc.beta/h
            extra = sign*bc.beta/(2*h) if boundary_order == "3p2" else 0
            values[1, side] = (evaluate(bc.value, tau) - adjacent*first[j] - extra*first[jj])/diagonal

    for k in range(1, nt):
        old, previous = values[k], values[k-1]
        lower = np.zeros(nx + 1)
        diagonal = np.full(nx + 1, mass)
        upper = np.zeros(nx + 1)
        lower[1:-1] = -theta*tau**2*minus
        diagonal[1:-1] -= theta*tau**2*center
        upper[1:-1] = -theta*tau**2*plus
        operator_time = t[k+1] if theta else t[k]
        rhs = 2*old - (1-d*tau/2)*previous
        rhs[1:-1] += tau**2 * (
            (1-theta)*(minus*old[:-2] + center*old[1:-1] + plus*old[2:])
            + evaluate(source, x[1:-1], operator_time)
        )
        for side, bc in ((0, left_boundary), (-1, right_boundary)):
            sign = -1 if side == 0 else 1
            j, jj = (1, 2) if side == 0 else (-2, -3)
            if bc.beta == 0:
                diagonal[side] = bc.alpha
                rhs[side] = evaluate(bc.value, t[k+1])
            elif boundary_order == "2p2":
                # Исключаем фиктивный узел через центральную разность u_x,
                # затем применяем PDE на границе, включая d*u_t.
                factor = sign*2*a/h + b
                edge_center = c - 2*a/h**2 - factor*bc.alpha/bc.beta
                neighbor = 2*a/h**2
                forcing = (factor*evaluate(bc.value, operator_time)/bc.beta
                           + evaluate(source, x[side], operator_time))
                diagonal[side] = mass - theta*tau**2*edge_center
                rhs[side] += tau**2 * (
                    (1-theta)*(edge_center*old[side] + neighbor*old[j]) + forcing
                )
                if side == 0:
                    upper[side] = -theta*tau**2*neighbor
                else:
                    lower[side] = -theta*tau**2*neighbor
            else:
                factor = 1 if boundary_order == "2p1" else 1.5
                diagonal[side] = bc.alpha + sign*factor*bc.beta/h
                adjacent = -sign*(1 if boundary_order == "2p1" else 2)*bc.beta/h
                extra = sign*bc.beta/(2*h) if boundary_order == "3p2" else 0
                rhs[side] = evaluate(bc.value, t[k+1])
                if theta == 0:
                    rhs[side] -= (adjacent*rhs[j] + extra*rhs[jj])/mass
                elif side == 0:
                    upper[0] = adjacent
                    if extra:
                        if abs(upper[1]) < 1e-14:
                            raise ArithmeticError("Нельзя исключить U2; измените сетку.")
                        multiplier = extra/upper[1]
                        diagonal[0] -= multiplier*lower[1]
                        upper[0] -= multiplier*diagonal[1]
                        rhs[0] -= multiplier*rhs[1]
                else:
                    lower[-1] = adjacent
                    if extra:
                        if abs(lower[-2]) < 1e-14:
                            raise ArithmeticError("Нельзя исключить U[N-2]; измените сетку.")
                        multiplier = extra/lower[-2]
                        lower[-1] -= multiplier*diagonal[-2]
                        diagonal[-1] -= multiplier*upper[-2]
                        rhs[-1] -= multiplier*rhs[-2]
        if theta == 0:
            if np.any(np.abs(diagonal) < 1e-14):
                raise ArithmeticError("Граничная формула вырождена на выбранной сетке.")
            values[k+1] = rhs/diagonal
        else:
            tolerance = 32*np.finfo(float).eps*max(
                np.max(np.abs(diagonal)), np.max(np.abs(lower)), np.max(np.abs(upper)), 1,
            )
            values[k+1] = thomas_algorithm(
                list(zip(lower, diagonal, upper)), rhs,
                check_diagonal_dominance=False, denominator_tolerance=tolerance,
            )
        if not np.all(np.isfinite(values[k+1])):
            raise ArithmeticError("Решение переполнилось; проверьте шаги и устойчивость.")
    return x, t, values
