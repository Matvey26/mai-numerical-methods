"""Интерфейс лабораторной 7. Запуск: streamlit run labs/lab7_streamlit.py."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_reference import load_problem_functions
from lab5_streamlit import convergence_figure, evaluate, style_figure
from nm.pde.elliptic import solve_elliptic


DEFAULT_CODE = '''def source(x, y):
    return 0.0

def left_value(y):
    return np.cos(y)

def right_value(y):
    return 0.0

def bottom_value(x):
    return np.exp(-x) * np.cos(x)

def top_value(x):
    return 0.0

exact = variant_exact
'''

METHODS = {"Либман": "liebmann", "Зейдель": "seidel", "Верхняя релаксация": "sor"}
COLORS = {"Либман": "#60a5fa", "Зейдель": "#fb923c", "Верхняя релаксация": "#34d399"}
DIRECTIONS = ("Обе координаты", "Только x", "Только y")


def load_functions(code, parameters):
    """Редактор локального приложения выполняет доверенный Python-код."""
    original = (parameters["b_x"] == 2 and parameters["b_y"] == 0 and parameters["c"] == 3
                and np.isclose(parameters["length_x"], np.pi/2, rtol=0, atol=1e-8)
                and np.isclose(parameters["length_y"], np.pi/2, rtol=0, atol=1e-8))
    formula = "def exact(x, y):\n    return np.exp(-x) * np.cos(x) * np.cos(y)"
    return load_problem_functions(code, parameters, DEFAULT_CODE, formula, original,
                                  ("source", "left_value", "right_value", "bottom_value", "top_value"))


def solve(parameters, functions, nx, ny, method):
    start = perf_counter()
    x, y, u, history = solve_elliptic(
        parameters["b_x"], parameters["b_y"], parameters["c"], functions["source"],
        functions["left_value"], functions["right_value"],
        functions["bottom_value"], functions["top_value"],
        parameters["length_x"], parameters["length_y"], nx, ny, method,
        parameters["omega"], parameters["tolerance"], parameters["max_iterations"],
    )
    elapsed = perf_counter() - start
    error = None
    if functions["exact"] is not None:
        error = np.abs(u - evaluate(functions["exact"], x[None, :], y[:, None]))
    return dict(x=x, y=y, u=u, history=history, error=error, elapsed=elapsed)


def refinement_grids(nx, ny, levels, direction):
    if direction not in DIRECTIONS:
        raise ValueError("Неизвестное направление измельчения.")
    limit = ny if direction == "Только y" else nx
    if direction == "Обе координаты":
        limit = min(nx, ny)
    if not 2 <= levels <= limit+1:
        raise ValueError("Нужны различные размеры сетки на каждом уровне.")
    sizes_x = np.rint(np.linspace(nx, 2*nx, levels)).astype(int)
    sizes_y = np.rint(np.linspace(ny, 2*ny, levels)).astype(int)
    if direction == "Только x":
        sizes_y.fill(ny)
    if direction == "Только y":
        sizes_x.fill(nx)
    return list(zip(sizes_x.tolist(), sizes_y.tolist()))


def calculate(parameters, functions, grids, methods, direction):
    """На базовой сетке сохраняем поле, на остальных — только показатели."""
    runs, rows, failures = {}, [], []
    for name in methods:
        previous_h = previous_error = None
        for k, (nx, ny) in enumerate(grids):
            try:
                run = solve(parameters, functions, nx, ny, METHODS[name])
            except (ValueError, ArithmeticError) as exc:
                failures.append(f"{name}, {nx} × {ny}: {exc}")
                break
            if k == 0:
                runs[name] = run
            hx, hy = parameters["length_x"]/nx, parameters["length_y"]/ny
            h = hy if direction == "Только y" else hx
            iterations = len(run["history"]) - 1
            row = {"Метод": name, "Nₓ": nx, "Nᵧ": ny, "hₓ": hx, "hᵧ": hy,
                   "Итерации": iterations, "Время решения, с": run["elapsed"],
                   "На итерацию, мкс": run["elapsed"] * 1e6 / iterations if iterations else None,
                   "Невязка": run["history"][-1]}
            if run["error"] is not None:
                error = float(run["error"].max())
                order = None
                if previous_error and error > 0:
                    order = np.log(previous_error/error)/np.log(previous_h/h)
                row.update(E=error, p=order)
                previous_h, previous_error = h, error
            rows.append(row)
    return dict(runs=runs, rows=rows, failures=failures, direction=direction)


def main():
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Эллиптическое уравнение", layout="wide")
    st.title("Эллиптическое уравнение")
    st.latex(r"u_{xx}+u_{yy}+b_xu_x+b_yu_y+cu=f(x,y),\quad "
             r"0<x<L_x,\quad 0<y<L_y")
    with st.form("parameters"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Уравнение и область**")
            b_x = st.number_input("bₓ", value=2.0)
            b_y = st.number_input("bᵧ", value=0.0)
            c = st.number_input("c", value=3.0)
            length_x = st.number_input("Lₓ", min_value=0.000001, value=np.pi/2, format="%.8f")
            length_y = st.number_input("Lᵧ", min_value=0.000001, value=np.pi/2, format="%.8f")
        with col2:
            st.markdown("**Метод и точность**")
            selection = st.selectbox("Итерационный метод", ["Все", *METHODS])
            omega = st.number_input("ω для верхней релаксации", min_value=1.0, max_value=1.999,
                                    value=1.7, step=.05, format="%.3f")
            tolerance = st.number_input("Допуск по максимальной невязке", min_value=1e-13,
                                        value=1e-8, format="%.2e")
            max_iterations = st.number_input("Предел итераций", min_value=1, value=30000, step=1000)
        with col3:
            st.markdown("**Сетка и измельчение**")
            nx = st.number_input("Nₓ", min_value=2, max_value=120, value=40, step=1)
            ny = st.number_input("Nᵧ", min_value=2, max_value=120, value=40, step=1)
            direction = st.selectbox("Измельчать", DIRECTIONS)
            # Форма отправляет все параметры одновременно. Совпадающие уровни
            # на очень грубой сетке проверяются по отправленным Nₓ и Nᵧ.
            levels = st.number_input("Число сеток", min_value=2, max_value=10, value=3, step=1)
            st.caption("Nₓ и Nᵧ — числа интервалов. Для выбранной координаты число интервалов удваивается от первой сетки к последней.")
        st.markdown("**Функции на Python**")
        st.caption("Условия Дирихле задаются на четырёх сторонах. Доступны np, length_x, length_y, b_x, b_y, c. Функции принимают массивы NumPy или возвращают константу.")
        st.caption("variant_exact задаёт точное решение варианта 8. Для изменённой задачи можно задать свою функцию exact(x, y).")
        code = st.text_area("source, left_value, right_value, bottom_value, top_value, exact",
                            value=DEFAULT_CODE, height=320)
        st.caption("Редактор выполняет доверенный Python-код на вашем компьютере.")
        submitted = st.form_submit_button("Рассчитать", type="primary")

    if submitted:
        st.session_state.pop("lab7_result", None)
        parameters = dict(length_x=length_x, length_y=length_y, b_x=b_x, b_y=b_y, c=c,
                          omega=omega, tolerance=tolerance, max_iterations=max_iterations)
        try:
            functions = load_functions(code, parameters)
            grids = refinement_grids(nx, ny, levels, direction)
            with st.spinner("Решаю задачу на выбранных сетках…"):
                st.session_state.lab7_result = calculate(
                    parameters, functions, grids, METHODS if selection == "Все" else [selection], direction,
                )
        except Exception as exc:
            st.error(f"Расчёт не выполнен: {exc}")

    if "lab7_result" not in st.session_state:
        st.info("Задайте параметры и нажмите «Рассчитать». По умолчанию выбран вариант 8.")
        return
    result = st.session_state.lab7_result
    for message in result["failures"]:
        st.warning(message)
    if not result["runs"]:
        return
    shown = st.selectbox("Метод для карты решения и ошибки", list(result["runs"]))
    run = result["runs"][shown]
    compare = run["error"] is not None
    if not compare:
        st.info("Для этой задачи задайте exact(x, y), чтобы сравнить результат с точным решением.")
    error_scale = [
        (0.0, "rgb(0,0,0)"), (0.2, "rgb(66,10,104)"), (0.4, "rgb(147,38,103)"),
        (0.6, "rgb(221,81,58)"), (0.8, "rgb(252,165,10)"), (1.0, "rgb(252,255,164)"),
    ]
    left, right = st.columns(2) if compare else (st.container(), None)
    for column, title, field, scale, label in (
        (left, "Численное решение", "u", "Viridis", "u"),
        (right, "Абсолютная погрешность", "error", error_scale, "|u − U|"),
    ):
        if column is None:
            continue
        with column:
            st.markdown(f"**{title}**")
            x, y, data = run["x"], run["y"], run[field]
            zero_error = field == "error" and data.max() == 0
            fig = go.Figure(go.Heatmap(
                x=x, y=y, z=data, colorscale=scale,
                zmin=0 if field == "error" else None,
                zmax=(1 if zero_error else float(data.max())) if field == "error" else None,
                showscale=not zero_error,
                colorbar=dict(title=label, thickness=12, outlinewidth=0,
                              nticks=5, tickformat=".1e" if field == "error" else ".3~g"),
                hovertemplate="x = %{x:.4g}<br>y = %{y:.4g}<br>"
                              + label + " = %{z:.5g}<extra></extra>",
            ))
            if data.min() < data.max():
                fig.add_contour(x=x, y=y, z=data, ncontours=8, contours_coloring="none",
                                line=dict(color="rgba(255,255,255,0.48)", width=1),
                                showscale=False, hoverinfo="skip")
            style_figure(fig, "x", "y")
            fig.update_layout(height=490, margin=dict(l=44, r=12, t=24, b=44))
            fig.update_xaxes(range=[x[0], x[-1]], constrain="domain", showgrid=False)
            fig.update_yaxes(range=[y[0], y[-1]], constrain="domain", scaleanchor="x",
                             showgrid=False)
            st.plotly_chart(fig, width="stretch", theme=None)

    left, right = st.columns(2) if compare else (st.container(), None)
    with left:
        st.markdown("**Сходимость итераций на базовой сетке**")
        fig = go.Figure()
        for name, data in result["runs"].items():
            history = data["history"]
            iterations = np.flatnonzero(history > 0)
            fig.add_scatter(x=iterations, y=history[iterations], name=name,
                            mode="lines", line=dict(color=COLORS[name]))
        style_figure(fig, "Номер итерации", "Максимальная невязка")
        fig.update_yaxes(type="log")
        st.plotly_chart(fig, width="stretch")
    if compare:
        with right:
            st.markdown("**Погрешность при измельчении сетки**")
            step = "hᵧ" if result["direction"] == "Только y" else "hₓ"
            series = {
                name: dict(rows=[row for row in result["rows"] if row["Метод"] == name],
                           line=dict(color=COLORS[name]))
                for name in result["runs"]
            }
            st.plotly_chart(convergence_figure(series, step), width="stretch")
            st.caption("Наклон прямой в логарифмических координатах даёт оценку порядка по всем сеткам.")
    with st.expander("Сетки, ошибки и порядки" if compare else "Сетки и итерации", expanded=True):
        st.dataframe(result["rows"], hide_index=True, width="stretch", column_config={
            "Время решения, с": st.column_config.NumberColumn(format="%.6f"),
            "На итерацию, мкс": st.column_config.NumberColumn(
                format="%.2f", help="Время решения, включая подготовку сетки, делённое на число итераций."),
        })


if __name__ == "__main__":
    main()
