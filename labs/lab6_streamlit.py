"""Интерфейс лабораторной 6. Запуск: streamlit run labs/lab6_streamlit.py."""

import ast
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nm.pde.hyperbolic import solve_hyperbolic
from nm.pde.parabolic import BoundaryCondition
from lab5_streamlit import (
    BOUNDARIES, check_workload, evaluate, solution_animation,
    style_figure, curve_style, show_convergence,
)


DEFAULT_CODE = '''def initial(x):
    return 0.0

def velocity(x):
    return 2 * np.exp(-x) * np.sin(x)

def source(x, t):
    return 0.0

def left_value(t):
    return 0.0

def right_value(t):
    return 0.0

exact = variant_exact
'''

VARIANT_COEFFICIENTS = dict(a=1, b=2, c=-3, d=2)
SCHEMES = {"Явная (крест)": 0.0, "Неявная": 1.0}
INITIAL_ORDERS = {"Первый порядок": 1, "Второй порядок": 2}


def load_functions(code, parameters):
    """Python-код доверенного локального пользователя."""
    def variant_exact(x, t):
        return np.exp(-t-x) * np.sin(x) * np.sin(2*t)

    namespace = {"np": np, "variant_exact": variant_exact, "auto_exact": variant_exact, **parameters}
    exec(compile(code, "<functions>", "exec"), namespace)
    names = ("initial", "velocity", "source", "left_value", "right_value")
    for name in names:
        if not callable(namespace.get(name)):
            raise ValueError(f"Определите функцию {name} в редакторе.")
    original = all(parameters[key] == value for key, value in VARIANT_COEFFICIENTS.items())
    if namespace.get("exact") is variant_exact:
        template = code.replace("exact = auto_exact", "exact = variant_exact")
        original = (original and ast.dump(ast.parse(template)) == ast.dump(ast.parse(DEFAULT_CODE))
                    and parameters["left"] == 0 and np.isclose(parameters["right"], np.pi, rtol=0, atol=1e-8)
                    and parameters["beta_left"] == parameters["beta_right"] == 0
                    and parameters["alpha_left"] != 0 and parameters["alpha_right"] != 0)
    if not original:
        namespace["exact"] = None
    elif namespace.get("exact") is not None and not callable(namespace["exact"]):
        raise ValueError("Задайте функцию exact(x, t) или exact = None.")
    names += ("exact",)
    namespace.setdefault("exact", None)
    return {name: namespace[name] for name in names}


def refinement_grids(parameters, nx, levels, sigma):
    """Сетки от nx до 2*nx с постоянными σ = a*τ²/h² и T."""
    if not 2 <= levels <= nx + 1 or sigma <= 0:
        raise ValueError("Нужны от 2 до Nₓ + 1 сеток и σ > 0.")
    spatial = np.rint(np.linspace(nx, 2*nx, levels)).astype(int)
    divisor = int(np.gcd.reduce(spatial))
    length = parameters["right"] - parameters["left"]
    # Nₓ = d*m, Nₜ = q*m. Общий q сохраняет τ/h при целых Nₜ.
    q = max(1, int(np.ceil(parameters["final_time"] * np.sqrt(parameters["a"]/sigma)
                           * divisor/length)))
    return [(int(n), q*(int(n)//divisor)) for n in spatial]


def solve(parameters, functions, nx, nt):
    left_bc = BoundaryCondition(parameters["alpha_left"], parameters["beta_left"], functions["left_value"])
    right_bc = BoundaryCondition(parameters["alpha_right"], parameters["beta_right"], functions["right_value"])
    x, t, u = solve_hyperbolic(
        parameters["a"], parameters["b"], parameters["c"], parameters["d"],
        functions["source"], functions["initial"], functions["velocity"],
        left_bc, right_bc, parameters["left"], parameters["right"],
        parameters["final_time"], nx, nt, parameters["theta"],
        parameters["boundary_order"], parameters["initial_order"],
    )
    if functions["exact"] is None:
        return x, t, u, None
    error = np.array([np.max(np.abs(layer-evaluate(functions["exact"], x, time)))
                      for time, layer in zip(t, u)])
    return x, t, u, error


def convergence(parameters, functions, grids, error_norm):
    rows = []
    for nx, nt in grids:
        _, _, _, error = solve(parameters, functions, nx, nt)
        h = (parameters["right"]-parameters["left"])/nx
        tau = parameters["final_time"]/nt
        value = float(error[-1] if error_norm == "При t = T" else error.max())
        row = {"Nₓ": nx, "Nₜ": nt, "h": h, "τ": tau,
               "σ = aτ²/h²": parameters["a"]*tau**2/h**2, "E": value, "p": None}
        if rows and value > 0 and rows[-1]["E"] > 0:
            row["p"] = float(np.log(rows[-1]["E"]/value)/np.log(rows[-1]["h"]/h))
        rows.append(row)
    return rows


def selected_combinations(scheme, boundary, initial_order):
    schemes = SCHEMES.items() if scheme == "Все" else [(scheme, SCHEMES[scheme])]
    boundaries = BOUNDARIES.items() if boundary == "Все" else [(boundary, BOUNDARIES[boundary])]
    orders = INITIAL_ORDERS.values() if initial_order == "Все" else [INITIAL_ORDERS[initial_order]]
    return [(f"{name} · {boundary_mode} · начальная скорость: {order}-й порядок", theta, boundary_mode, order)
            for name, theta in schemes for _, boundary_mode in boundaries for order in orders]


def calculate(parameters, functions, nx, nt, levels, sigma, error_norm, combinations):
    grid = refinement_grids(parameters, nx, levels, sigma) if functions["exact"] is not None else []
    check_workload(([(nx, nt)] + grid)*len(combinations))
    x = np.linspace(parameters["left"], parameters["right"], nx+1)
    t = np.linspace(0, parameters["final_time"], nt+1)
    exact = None
    if functions["exact"] is not None:
        exact = np.array([evaluate(functions["exact"], x, time) for time in t])
    runs, failures, rows, study_failures = {}, {}, {}, {}
    for name, theta, boundary_order, initial_order in combinations:
        settings = {**parameters, "theta": theta, "boundary_order": boundary_order,
                    "initial_order": initial_order}
        try:
            _, _, u, error = solve(settings, functions, nx, nt)
            runs[name] = dict(u=u, error=error, parameters=settings)
        except Exception as exc:
            failures[name] = str(exc)
        if not grid:
            continue
        try:
            rows[name] = dict(rows=convergence(settings, functions, grid, error_norm),
                              parameters=settings)
        except Exception as exc:
            study_failures[name] = str(exc)
    return dict(x=x, t=t, exact=exact, runs=runs, failures=failures,
                study=dict(series=rows, failures=study_failures), parameters=parameters, norm=error_norm)


def main():
    import streamlit as st

    st.set_page_config(page_title="Гиперболическое уравнение", layout="wide")
    st.title("Гиперболическое уравнение")
    st.latex(r"u_{tt} + d u_t = a u_{xx} + b u_x + c u + f(x,t),\qquad \alpha u + \beta u_x = g(t)")
    st.caption("Производная на обеих границах направлена вдоль оси x. Nₓ и Nₜ — число интервалов. σ = aτ²/h².")

    with st.form("parameters"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Уравнение и область**")
            st.caption("Исходные коэффициенты варианта 8: a = 1, b = 2, c = −3, d = 2.")
            a = st.number_input("a", value=1.0, min_value=0.000001, format="%.6f")
            b = st.number_input("b", value=2.0)
            c = st.number_input("c", value=-3.0)
            d = st.number_input("d (при uₜ)", value=2.0)
            left = st.number_input("Левая граница", value=0.0)
            right = st.number_input("Правая граница", value=float(np.pi), format="%.8f")
            final_time = st.number_input("Конечное время T", value=1.0, min_value=0.000001, format="%.6f")
        with col2:
            st.markdown("**Схема и сетка**")
            scheme = st.selectbox("Схема", ["Все", *SCHEMES])
            boundary = st.selectbox("Аппроксимация граничных условий", ["Все", *BOUNDARIES])
            initial_order = st.selectbox("Порядок аппроксимации начальной скорости", ["Все", *INITIAL_ORDERS])
            nx = st.number_input("Nₓ", min_value=3, max_value=10000, value=20, step=1)
            nt = st.number_input("Nₜ", min_value=1, max_value=1000000, value=100, step=1)
            levels = st.number_input("Число сеток для сравнения", min_value=2, max_value=min(15, nx + 1), value=min(5, nx + 1), step=1)
            st.caption("Nₓ равномерно меняется от исходного значения до удвоенного: h уменьшается до h/2.")
            sigma = st.number_input("Целевая σ для совместного измельчения", min_value=0.000001, value=0.4, format="%.6f")
            error_norm = st.selectbox("Ошибка для графиков сходимости", ["При t = T", "Максимум по всем слоям"])
        with col3:
            st.markdown("**Граничные условия**")
            alpha_left = st.number_input("α слева", value=1.0)
            beta_left = st.number_input("β слева", value=0.0)
            alpha_right = st.number_input("α справа", value=1.0)
            beta_right = st.number_input("β справа", value=0.0)
            st.caption("g(t) слева и справа задаются функциями left_value и right_value ниже.")
            st.caption("В варианте 8 обе границы Дирихле, поэтому три способа их аппроксимации дают одинаковый результат.")
        st.markdown("**Функции на Python**")
        st.caption("Доступны np, a, b, c, d, left, right, final_time. Можно писать def или lambda. Функции initial(x), velocity(x), source(x, t), exact(x, t) должны принимать массив x; константы тоже допустимы.")
        st.caption("variant_exact задаёт точное решение варианта 8. При изменении коэффициентов выводятся только численные решения.")
        code = st.text_area("initial, velocity, source, left_value, right_value, exact", value=DEFAULT_CODE, height=340)
        st.caption("Код выполняется как обычный Python с правами процесса. Используйте собственный доверенный код; интерфейс предназначен для локального запуска.")
        submitted = st.form_submit_button("Рассчитать", type="primary")

    if submitted:
        parameters = dict(a=a, b=b, c=c, d=d, left=left, right=right, final_time=final_time,
                          alpha_left=alpha_left, beta_left=beta_left,
                          alpha_right=alpha_right, beta_right=beta_right)
        st.session_state.pop("result", None)
        try:
            if right <= left:
                raise ValueError("Координата правой границы должна быть больше координаты левой.")
            functions = load_functions(code, parameters)
            with st.spinner("Вычисляю выбранные сочетания схем и аппроксимаций…"):
                st.session_state.result = calculate(
                    parameters, functions, nx, nt, levels, sigma, error_norm,
                    selected_combinations(scheme, boundary, initial_order))
        except Exception as exc:
            st.error(f"Расчёт не выполнен: {type(exc).__name__}: {exc}")

    if "result" not in st.session_state:
        st.info("Задайте параметры и нажмите «Рассчитать». По умолчанию: вариант 8, u* = exp(−t−x) sin(x) sin(2t).")
        return
    result = st.session_state.result
    if "study" not in result:
        st.info("Нажмите «Рассчитать» для обновлённого сравнения схем.")
        return
    x, t = result["x"], result["t"]
    h, tau = x[1] - x[0], t[1] - t[0]
    st.caption(f"Результаты последнего расчёта: h = {h:.6g}, τ = {tau:.6g}, σ = {result['parameters']['a'] * tau**2 / h**2:.6g}. Изменения формы применяются кнопкой «Рассчитать».")
    import plotly.graph_objects as go

    for name, message in result["failures"].items():
        st.warning(f"{name}: {message}")
    compare = result["exact"] is not None
    if not compare:
        st.info("Сравнение с точным решением отключено для выбранных параметров задачи.")
        if not result["runs"]:
            return
    solution_col, error_col = st.columns(2) if compare else (st.container(), None)
    with solution_col:
        st.markdown("**Решение u(x, t)**")
        fig = solution_animation(x, t, result["runs"], result["exact"])
        # HTML сохраняет frames Plotly; управление целиком внутри браузера.
        st.iframe(fig.to_html(include_plotlyjs=True, full_html=False,
                                    auto_play=False, config=dict(displaylogo=False, responsive=True)),
                        height=500)
        if len(fig.frames) < len(t):
            st.caption(f"Показано {len(fig.frames)} из {len(t)} временных слоёв.")
    if not compare:
        return
    with error_col:
        st.markdown("**Ошибка по времени: сравнение схем**")
        fig = go.Figure()
        for name, run in result["runs"].items():
            fig.add_trace(go.Scatter(x=t, y=run["error"], mode="lines", name=name,
                                    line=curve_style(run["parameters"])))
        style_figure(fig, "t", "maxᵢ |uᵢ − u*(xᵢ, t)|")
        st.plotly_chart(fig, width="stretch")
        st.caption("Общая сетка h, τ. Цвет — схема; штрих — аппроксимация: 2p1, 3p2, 2p2; толщина — порядок аппроксимации начальной скорости (1 или 2). Клик по легенде скрывает кривую.")

    st.caption(f"Мера ошибки при измельчении: {result['norm']}.")
    with st.columns(2)[0]:
        show_convergence(st, result["study"], "Измельчение h и τ при σ = const")
    st.caption("Используется заданное число сеток от Nₓ до 2Nₓ. Шаги τ подобраны совместно: σ и конечное время T одинаковы для всех пар. Из-за целого числа временных интервалов фактическая σ может быть ниже целевой; её значение приведено в таблице.")



if __name__ == "__main__":
    main()
