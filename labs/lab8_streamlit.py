"""Интерфейс лабораторной 8. Запуск: streamlit run labs/lab8_streamlit.py."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab5_streamlit import convergence_figure, evaluate, style_figure
from nm.pde.splitting import solve_splitting


METHODS = {"Переменные направления": "adi", "Дробные шаги": "fractional"}
COLORS = {"adi": "#60a5fa", "fractional": "#fb923c"}
DEFAULT_CODE = '''def initial(x, y):
    return x*y

def source(x, y, t):
    return -x*y*np.sin(t)

def exact(x, y, t):
    return x*y*np.cos(t)
'''
VARIANT10_CODE = '''def initial(x, y):
    return 0.

def source(x, y, t):
    return np.sin(x)*np.sin(y)*(np.cos(t) + (a+b)*np.sin(t))

def exact(x, y, t):
    return np.sin(x)*np.sin(y)*np.sin(t)
'''


def load_functions(code, a, b):
    namespace = {"np": np, "a": a, "b": b}
    exec(compile(code, "<functions>", "exec"), namespace)
    for name in ("initial", "source", "exact"):
        if not callable(namespace.get(name)):
            raise ValueError(f"Определите функцию {name} в редакторе.")
    return {name: namespace[name] for name in ("initial", "source", "exact")}


def solve(parameters, functions, nx, ny, nt, method):
    x, y, t, u = solve_splitting(
        parameters["a"], parameters["b"], functions["source"], functions["initial"],
        parameters["final_time"], nx, ny, nt, method, variant=parameters.get("variant", 8),
    )
    error = np.array([np.max(abs(layer-evaluate(functions["exact"], x[None, :], y[:, None], time)))
                      for time, layer in zip(t, u)])
    return x, y, t, u, error


AXES = {"hₓ": 0, "hᵧ": 1, "τ": 2}


# Сетки варианта 10 при a=b=1, T=5. Обе схемы используют одни и те же узлы.
# По времени сгущаем обе координаты, по пространству — другую координату и время.
STUDY_GRIDS = {"τ": (128, 128, 16), "hₓ": (8, 24, 1500), "hᵧ": (24, 8, 1500)}


def refinement_grids(nx, ny, nt, levels, *, separate=False):
    """Каждый шаг уменьшаем отдельно, два остальных шага фиксированы."""

    grids = {}
    for name, axis in AXES.items():
        base = STUDY_GRIDS[name] if separate else (nx, ny, nt)
        if not 2 <= levels <= base[axis] + 1:
            raise ValueError(f"Для {name} можно выбрать от 2 до {base[axis]+1} сеток.")
        counts = np.unique(np.rint(np.linspace(base[axis], 2*base[axis], levels)).astype(int))
        grids[name] = [base[:axis] + (int(n),) + base[axis+1:] for n in counts]
    return grids


def calculate(parameters, functions, grid: tuple[int, int, int], methods, levels: int, norm, *, separate=False):
    grids = refinement_grids(*grid, levels, separate=separate)
    sizes = {grid}
    for series in grids.values():
        sizes.update(series)
    work = [int(np.prod([n+1 for n in point])) for point in sizes]
    # В отдельном режиме три независимые серии вычисляются последовательно.
    budget = 24_000_000 if separate else 12_000_000
    if max(work) > 2_000_000 or sum(work)*len(methods) > budget:
        raise ValueError("Уменьшите число интервалов или число сеток для сравнения.")

    runs, rows = {}, []
    base_grid = None
    for method in methods:
        errors = {}
        for point in sorted(sizes):
            nx, ny, nt = point
            x, y, t, u, error = solve(parameters, functions, nx, ny, nt, method)
            errors[point] = error[-1] if norm == "При t = T" else error.max()
            if point == grid:
                runs[method] = dict(u=u, error=error)
                base_grid = (x, y, t)
        for name, series in grids.items():
            length = base_grid[AXES[name]][-1]
            previous_step = previous_error = None
            for point in series:
                step = length / point[AXES[name]]
                error = errors[point]
                order = None
                if previous_error is not None and min(previous_error, error) > 0:
                    order = np.log(previous_error/error) / np.log(previous_step/step)
                rows.append({"Ось": name, "Метод": method, "Nₓ": point[0], "Nᵧ": point[1],
                             "Nₜ": point[2], "Шаг": step, "E": float(error), "p": order})
                previous_step, previous_error = step, error
    if base_grid is None:
        raise ValueError("Для расчёта выберите хотя бы одну схему.")
    base_x, base_y, base_t = base_grid
    exact = np.array([evaluate(functions["exact"], base_x[None, :], base_y[:, None], time)
                      for time in base_t])
    return dict(x=base_x, y=base_y, t=base_t, runs=runs, rows=rows, exact=exact, norm=norm)


def order_figure(rows, axis):
    """Наклон по всем сеткам для каждой схемы при фиксированных остальных шагах."""
    series = {}
    for name, method in METHODS.items():
        points = [{axis: r["Шаг"], "E": r["E"]} for r in rows
                  if r["Ось"] == axis and r["Метод"] == method
                  and np.isfinite(r["E"]) and r["E"] > 0]
        if points:
            series[name] = dict(rows=points, line=dict(color=COLORS[method]))
    fig = convergence_figure(series, axis, show_fit=True)
    fig.update_layout(height=490, margin=dict(t=60, b=115), legend_font_size=12)
    if fig.layout["updatemenus"]:
        fig.update_layout(updatemenus=[dict(y=-.2, bgcolor="#dbeafe", font_color="#132139")])
    return fig


def show_order(st, result):
    st.subheader("Наблюдаемый порядок точности")
    axis = st.radio("Изменяемый шаг", ["τ", "hₓ", "hᵧ"], horizontal=True)
    rows = [r for r in result["rows"] if r["Ось"] == axis]
    counts = []
    for key in ("Nₓ", "Nᵧ", "Nₜ"):
        values = sorted({row[key] for row in rows})
        counts.append(f"{key} = " + " → ".join(map(str, values)))
    st.caption(" · ".join(counts))
    chart, table = st.columns([3, 2])
    with chart:
        fig = order_figure(rows, axis)
        if fig.data:
            st.plotly_chart(fig, width="stretch", theme=None)
            if fig.layout["updatemenus"]:
                st.caption("Точки — ошибки на отдельных сетках. Прямые построены по всем точкам каждой "
                           "схемы методом наименьших квадратов. Под графиком можно выбрать схему для угла.")
        for name, method in METHODS.items():
            if method in result["runs"] and sum(r["Метод"] == method and np.isfinite(r["E"])
                                                and r["E"] > 0 for r in rows) < 2:
                st.warning(f"{name} — для оценки наклона нужны хотя бы две положительные конечные ошибки.")
    with table:
        st.markdown(f"**Ошибка относительно аналитического решения · {result['norm']}**")
        st.latex(r"E \approx C\," + {"τ": r"\tau", "hₓ": "h_x", "hᵧ": "h_y"}[axis]
                 + r"^{p},\qquad p=\tan\alpha")
        scope = "на последнем слое" if result["norm"] == "При t = T" else "по всем слоям"
        st.caption(f"E — максимальная разность по модулю между численным и точным решениями {scope}. "
                   "Если наклон сохранится, при уменьшении шага вдвое ошибка составит примерно E / 2ᵖ.")
        if result.get("standard") and result["variant"] == 8:
            if axis == "τ":
                st.info("Для U = xy cos(t) обе пространственные вторые разности равны нулю. "
                        "МПН интегрирует источник по средней точке, МДШ — по трапециям. "
                        "Поэтому здесь для обеих схем ожидаем p ≈ 2 по времени.")
            else:
                st.info("U = xy cos(t) линейна по каждой координате. При фиксированном τ "
                        "ошибка почти постоянна. Наклон около нуля не показывает пространственный "
                        "порядок схемы. Для проверки выберите «Вариант 10».")
        elif result.get("standard") and result["variant"] == 10:
            expected = ("По времени ожидаем p ≈ 2 для МПН и p ≈ 1 для МДШ." if axis == "τ"
                        else f"По {axis} ожидаем p ≈ 2 для обеих схем.")
            st.info(expected + " Если ошибка от двух фиксированных шагов велика, наклон может отличаться.")
        else:
            st.caption("Два других шага фиксированы. Если их вклад в ошибку велик, "
                       "наклон может отличаться от теоретического порядка.")
        names = {method: name for name, method in METHODS.items()}
        st.dataframe([{"Схема": names[r["Метод"]], axis: r["Шаг"], "E": r["E"],
                       "p пары": r["p"]} for r in rows], hide_index=True, width="stretch", placeholder="—",
                     column_config={"E": st.column_config.NumberColumn(format="%.5e"),
                                    axis: st.column_config.NumberColumn(format="%.5g"),
                                    "p пары": st.column_config.NumberColumn(format="%.3f")})
        st.caption("В таблице p вычислен для двух соседних сеток. На графике p оценён по всей серии. "
                   "Нулевые ошибки исключены из логарифмов.")
    with st.expander("Все сетки и ошибки"):
        st.dataframe([{**r, "Метод": names[r["Метод"]]} for r in result["rows"]],
                     hide_index=True, width="stretch", placeholder="—", column_config={
                         "E": st.column_config.NumberColumn(format="%.6e")})


def heatmap(x, y, t, data, label):
    import plotly.graph_objects as go

    count = min(len(t), 120, max(2, 200_000 // (len(x)*len(y))))
    indices = np.unique(np.linspace(0, len(t)-1, count, dtype=int))
    low, high = float(data.min()), float(data.max())
    fig = go.Figure(go.Heatmap(x=x, y=y, z=data[0], colorscale="Viridis",
                               zmin=low, zmax=high if high > low else low+1e-14,
                               colorbar=dict(title=label), hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>%{z:.6g}<extra></extra>"))
    fig.frames = [go.Frame(name=str(k), data=[go.Heatmap(z=data[k])]) for k in indices]
    style_figure(fig, "x", "y")
    instant = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    fig.update_layout(height=510, margin=dict(t=20, b=95, l=45, r=25),
                      yaxis=dict(scaleanchor="x", scaleratio=1), xaxis=dict(constrain="domain"),
                      sliders=[dict(currentvalue=dict(prefix="t = "), y=-.08, steps=[
                          dict(label=f"{t[k]:.4g}", method="animate", args=[[str(k)], instant])
                          for k in indices])],
                      updatemenus=[dict(type="buttons", direction="right", x=0, y=-.32, buttons=[
                          dict(label="▶ Пуск", method="animate", args=[None, dict(
                              fromcurrent=True, frame=dict(duration=70, redraw=True),
                              transition=dict(duration=0))]),
                          dict(label="Ⅱ Пауза", method="animate", args=[[None], instant])])])
    return fig


def main():
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Двумерная теплопроводность", layout="wide")
    st.title("Двумерная теплопроводность")
    preset = st.selectbox("Задача", ["Вариант 8", "Вариант 10"])
    variant = 8 if preset == "Вариант 8" else 10
    default_code = DEFAULT_CODE if variant == 8 else VARIANT10_CODE
    if variant == 8:
        st.latex(r"u_t=a\,u_{xx}+b\,u_{yy}+f(x,y,t),\qquad 0<x,y<1")
        st.latex(r"u(0,y,t)=u(x,0,t)=0,\qquad u(1,y,t)=u_x(1,y,t),\quad u(x,1,t)=u_y(x,1,t)")
    else:
        st.latex(r"u_t=a\,u_{xx}+b\,u_{yy}+f(x,y,t),\qquad 0<x,y<\pi,\quad \mu=1")
        st.latex(r"u(0,y,t)=u(x,0,t)=0,\quad u_x(\pi,y,t)=-\sin y\sin t,\quad u_y(x,\pi,t)=-\sin x\sin t")
        st.caption("Подвариант 1 при a = b = 1. Граничные условия фиксированы при редактировании функций.")
    separate = variant == 10 and st.checkbox(
        "Отдельные сетки для каждого графика порядка точности", value=True,
        help="Сетки подобраны для a = b = 1 и T = 5. Снимите отметку, чтобы начинать все серии с вашей сетки.",
    )
    with st.form(f"parameters_{preset}"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Уравнение и время**")
            a = st.number_input("a", min_value=.000001, value=1.0, format="%.6f")
            b = st.number_input("b", min_value=.000001, value=1.0, format="%.6f")
            final_time = st.number_input("Конечное время T", min_value=.000001,
                                         value=5.0, format="%.6f")
        with col2:
            st.markdown("**Сетка для карты и ошибки по времени**" if separate else "**Сетка**")
            nx = st.number_input("Nₓ", min_value=3, max_value=500, value=30)
            ny = st.number_input("Nᵧ", min_value=3, max_value=500, value=30)
            nt = st.number_input("Nₜ", min_value=1, max_value=10000, value=40)
        with col3:
            st.markdown("**Сравнение методов**")
            selection = st.selectbox("Схема", ["Все", *METHODS])
            max_levels = 8 if separate else min(8, nx+1, ny+1, nt+1)
            levels = st.number_input("Число сеток по каждой оси", min_value=2,
                                     max_value=max_levels, value=min(4, max_levels))
            norm = st.selectbox("Ошибка при измельчении", ["При t = T", "Максимум по всем слоям"])
        if separate:
            st.caption("Для каждого графика программа удваивает число интервалов по выбранной оси. "
                       "Два других шага фиксированы внутри серии. Сетки подобраны для a = b = 1 и T = 5.")
        else:
            st.caption("При измельчении одной оси число её интервалов растёт до удвоенного. Два других шага фиксированы.")
        with st.expander("Функции задачи и аналитическое решение на Python"):
            st.caption("Доступны np, a и b. Функции принимают массивы координат NumPy. Редактор выполняет доверенный локальный Python-код.")
            code = st.text_area("initial, source, exact", value=default_code,
                                height=215, key=f"code_{preset}")
        submitted = st.form_submit_button("Рассчитать", type="primary")
    if submitted:
        st.session_state.pop("lab8_result", None)
        try:
            functions = load_functions(code, a, b)
            methods = list(METHODS.values()) if selection == "Все" else [METHODS[selection]]
            with st.spinner("Вычисляю решения и погрешности на выбранных сетках…"):
                result = calculate(dict(a=a, b=b, final_time=final_time, variant=variant), functions,
                                   (nx, ny, nt), methods, levels, norm, separate=separate)
                st.session_state.lab8_result = dict(result, preset=preset, variant=variant,
                                                       separate=separate, standard=code == default_code)
        except Exception as exc:
            st.error(f"Расчёт не выполнен: {exc}")
    result = st.session_state.get("lab8_result")
    if not result or result["preset"] != preset or result.get("separate", False) != separate:
        st.info("Задайте параметры и нажмите «Рассчитать».")
        return
    x, y, t = result["x"], result["y"], result["t"]
    if result.get("standard") and result["variant"] == 10:
        st.latex(r"U(x,y,t)=\sin x\sin y\sin t,\qquad h_x=\pi/N_x,\quad h_y=\pi/N_y")
    show_order(st, result)
    st.caption(f"Сетка для карты и ошибки по времени · hₓ = {x[1]:.5g}, hᵧ = {y[1]:.5g}, τ = {t[1]:.5g}.")
    names = {method: name for name, method in METHODS.items()}
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Распределение по пластине**")
        field = st.selectbox("Поле на карте", [names[m] for m in result["runs"]] + ["Точное решение"])
        if field == "Точное решение":
            data = result["exact"]
        else:
            data = result["runs"][METHODS[field]]["u"]
        fig = heatmap(x, y, t, data, "u")
        st.iframe(fig.to_html(include_plotlyjs=True, full_html=False, auto_play=False,
                              config=dict(displaylogo=False, responsive=True)), height=530)
    with col2:
        st.markdown("**Максимальная ошибка по времени**")
        fig = go.Figure()
        for method, run in result["runs"].items():
            fig.add_scatter(x=t, y=run["error"], name=names[method], line=dict(color=COLORS[method]))
        style_figure(fig, "t", "maxᵢⱼ |u − U|")
        st.plotly_chart(fig, width="stretch")


if __name__ == "__main__":
    main()
