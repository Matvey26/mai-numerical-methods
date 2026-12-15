"""Интерфейс лабораторной 5. Запуск: streamlit run labs/lab5_streamlit.py."""

from pathlib import Path
import sys

import numpy as np

# Позволяет запускать файл из checkout без установки пакета nm.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nm.pde.parabolic import BoundaryCondition, solve_parabolic


DEFAULT_CODE = '''def initial(x):
    return np.sin(x)

def source(x, t):
    return 0.0

def left_value(t):
    return np.exp((c - a) * t)

def right_value(t):
    return np.exp((c - a) * t)

def exact(x, t):
    return np.exp((c - a) * t) * np.sin(x)
'''

SCHEMES = {"Явная": 0.0, "Неявная": 1.0, "Кранк–Николсон": 0.5}
BOUNDARIES = {
    "Две точки, первый порядок": "2p1",
    "Три точки, второй порядок": "3p2",
    "Две точки, второй порядок (через уравнение)": "2p2",
}


def load_functions(code, parameters):
    """Python-код доверенного локального пользователя; это не песочница."""
    namespace = {"np": np, **parameters}
    exec(compile(code, "<functions>", "exec"), namespace)
    names = ("initial", "source", "left_value", "right_value", "exact")
    for name in names:
        if not callable(namespace.get(name)):
            raise ValueError(f"Определите функцию {name} в редакторе.")
    return {name: namespace[name] for name in names}


def evaluate(function, *args):
    """Константы транслируются на сетку; NaN/inf и неверные формы отклоняются."""
    shape = np.broadcast_shapes(*(np.shape(arg) for arg in args))
    values = np.broadcast_to(np.asarray(function(*args), dtype=float), shape)
    if not np.all(np.isfinite(values)):
        raise ValueError("Функция вернула NaN или бесконечность.")
    return values


def refinement_grids(parameters, nx, levels, sigma):
    """Заданное число сеток от nx до 2*nx; sigma и T постоянны."""
    if not 2 <= levels <= nx + 1:
        raise ValueError("Число сеток должно быть от 2 до Nₓ + 1.")
    spatial = np.rint(np.linspace(nx, 2 * nx, levels)).astype(int)
    # Nₓ = d*m, Nₜ = q*m²: tau/h² постоянно при целых Nₓ и Nₜ.
    # Округляем общий q один раз, а не Nₜ каждой пары независимо.
    divisor = int(np.gcd.reduce(spatial))
    length = parameters["right"] - parameters["left"]
    q = max(1, int(np.ceil(parameters["final_time"] * parameters["a"]
                           * divisor**2 / (sigma * length**2))))
    return [(int(n), q * (int(n) // divisor)**2) for n in spatial]


def check_workload(grids):
    if any((nx + 1) * (nt + 1) > 2_000_000 for nx, nt in grids):
        raise ValueError("Сетка слишком большая: уменьшите Nₓ, Nₜ или число сеток (лимит 2 млн узлов на расчёт).")
    if sum((nx + 1) * (nt + 1) for nx, nt in grids) > 8_000_000:
        raise ValueError("Слишком много расчётов: уменьшите число сеток или размеры сеток.")


def solve(parameters, functions, nx, nt):
    left_bc = BoundaryCondition(parameters["alpha_left"], parameters["beta_left"], functions["left_value"])
    right_bc = BoundaryCondition(parameters["alpha_right"], parameters["beta_right"], functions["right_value"])
    for bc in (left_bc, right_bc):
        if bc.alpha == bc.beta == 0:
            raise ValueError("У граничного условия α и β не могут одновременно равняться нулю.")
    x, t, u = solve_parabolic(
        parameters["a"], parameters["b"], parameters["c"],
        lambda x, t: evaluate(functions["source"], x, t),
        lambda x: evaluate(functions["initial"], x),
        left_bc, right_bc, parameters["left"], parameters["right"],
        parameters["final_time"], nx, nt, parameters["theta"], parameters["boundary_order"],
    )
    if not np.all(np.isfinite(u)):
        raise ValueError("Решение содержит NaN или бесконечность; проверьте функции и устойчивость схемы.")
    # По одному слою: не создаём дополнительную полную матрицу exact.
    error = np.array([np.max(np.abs(layer - evaluate(functions["exact"], x, time)))
                      for time, layer in zip(t, u)])
    return x, t, u, error


def convergence(parameters, functions, grids, error_norm):
    rows = []
    for nx, nt in grids:
        _, _, _, error = solve(parameters, functions, nx, nt)
        h = (parameters["right"] - parameters["left"]) / nx
        tau = parameters["final_time"] / nt
        value = float(error[-1] if error_norm == "При t = T" else error.max())
        row = {"Nₓ": nx, "Nₜ": nt, "h": h, "τ": tau,
               "σ = aτ/h²": parameters["a"] * tau / h**2, "E": value, "p": None}
        if rows and value > 0 and rows[-1]["E"] > 0:
            row["p"] = float(np.log(rows[-1]["E"] / value) / np.log(rows[-1]["h"] / h))
        rows.append(row)
    return rows


def solution_animation(x, t, runs, exact):
    import plotly.graph_objects as go

    # Ограничиваем объём кадров для браузера, сохраняя первый и последний слой.
    count = min(len(t), 300, max(2, 400_000 // (len(x) * (len(runs) + 1))))
    indices = np.unique(np.linspace(0, len(t) - 1, count, dtype=int))
    fig = go.Figure()
    for name, run in runs.items():
        fig.add_trace(go.Scatter(x=x, y=run["u"][0], mode="lines", name=name,
                                line=curve_style(run["parameters"])))
    arrays = [run["u"] for run in runs.values()]
    if exact is not None:
        fig.add_trace(go.Scatter(x=x, y=exact[0], mode="lines", name="Точное",
                                line=dict(color="#ffffff", dash="longdash", width=2)))
        arrays.append(exact)
    fig.frames = [go.Frame(name=str(k), traces=list(range(len(arrays))),
                          data=[go.Scatter(y=values[k]) for values in arrays]) for k in indices]
    low, high = min(v.min() for v in arrays), max(v.max() for v in arrays)
    padding = max((high - low) * 0.08, 1e-9)
    instant = dict(mode="immediate", frame=dict(duration=0, redraw=False),
                   transition=dict(duration=0))
    style_figure(fig, "x", "u")
    fig.update_layout(
        xaxis=dict(range=[float(x[0]), float(x[-1])], autorange=False),
        yaxis=dict(range=[float(low-padding), float(high+padding)], autorange=False),
        height=480, margin=dict(l=55, r=20, t=105, b=155),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.55,
                         xanchor="left", yanchor="top",
                         showactive=False, buttons=[
            dict(label="▶ Пуск", method="animate", args=[None, dict(
                mode="immediate", fromcurrent=True,
                frame=dict(duration=40, redraw=False),
                transition=dict(duration=30, easing="linear"))]),
            dict(label="Ⅱ Пауза", method="animate", args=[[None], instant]),
            dict(label="↺", method="animate", args=[["0"], instant]),
        ])],
        sliders=[dict(active=0, x=0, y=0, pad=dict(t=28),
                      currentvalue=dict(prefix="t = "), steps=[
            dict(label=f"{t[k]:.6g}", method="animate", args=[[str(k)], instant])
            for k in indices
        ])],
    )
    return fig


def style_figure(fig, xlabel, ylabel):
    fig.update_layout(
        height=420, template="plotly_dark", paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117", margin=dict(l=55, r=20, t=105, b=55),
        xaxis_title=xlabel, yaxis_title=ylabel,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=10)),
        font=dict(size=12),
    )


def selected_combinations(scheme, boundary):
    schemes = SCHEMES.items() if scheme == "Все" else [(scheme, SCHEMES[scheme])]
    boundaries = BOUNDARIES.items() if boundary == "Все" else [(boundary, BOUNDARIES[boundary])]
    return [(f"{name} · {order}", theta, order)
            for name, theta in schemes for _, order in boundaries]


def curve_style(parameters):
    style = dict(color={0: "#60a5fa", 1: "#fb923c", 0.5: "#34d399"}[parameters["theta"]],
                 dash={"2p1": "dot", "3p2": "dash", "2p2": "solid"}[parameters["boundary_order"]])
    if "initial_order" in parameters:
        style["width"] = 1.5 if parameters["initial_order"] == 1 else 3
    return style


def calculate(parameters, functions, nx, nt, levels, sigma, error_norm, combinations):
    grid = refinement_grids(parameters, nx, levels, sigma)
    check_workload(([(nx, nt)] + grid) * len(combinations))
    x = np.linspace(parameters["left"], parameters["right"], nx+1)
    t = np.linspace(0, parameters["final_time"], nt+1)
    exact = np.array([evaluate(functions["exact"], x, time) for time in t])
    runs, failures = {}, {}
    for name, theta, order in combinations:
        settings = {**parameters, "theta": theta, "boundary_order": order}
        try:
            _, _, u, error = solve(settings, functions, nx, nt)
            runs[name] = dict(u=u, error=error, parameters=settings)
        except Exception as exc:
            failures[name] = str(exc)
    rows, study_failures = {}, {}
    for name, theta, order in combinations:
        settings = {**parameters, "theta": theta, "boundary_order": order}
        try:
            rows[name] = dict(rows=convergence(settings, functions, grid, error_norm),
                              parameters=settings)
        except Exception as exc:
            study_failures[name] = str(exc)
    return dict(x=x, t=t, exact=exact, runs=runs, failures=failures,
                study=dict(series=rows, failures=study_failures), parameters=parameters, norm=error_norm)


def convergence_figure(series, step="h", *, show_fit=False):
    import plotly.graph_objects as go

    fig = go.Figure()
    style_figure(fig, f"log₁₀ {step}", "log₁₀ E")
    angle_options = []
    for name, run in series.items():
        h, error = np.array([(row[step], row["E"]) for row in run["rows"]]).T
        valid = np.isfinite(error) & (error > 0)
        lx, ly = np.log10(h[valid]), np.log10(error[valid])
        p = intercept = None
        if np.unique(lx).size >= 2:
            p, intercept = np.polyfit(lx, ly, 1)
        label = name if p is None else f"{name} (p≈{p:.2f})"
        line = run.get("line") or curve_style(run["parameters"])
        if show_fit:
            fig.add_scatter(x=lx, y=ly, name=label, mode="markers", legendgroup=name,
                            marker=dict(size=9, color=line["color"]),
                            customdata=np.column_stack((h[valid], error[valid])),
                            hovertemplate=step + " = %{customdata[0]:.6g}<br>E = %{customdata[1]:.6g}"
                                          + "<extra>" + name + "</extra>")
            if p is not None:
                ends = np.array([lx.min(), lx.max()])
                fig.add_scatter(x=ends, y=intercept + p*ends, mode="lines", line=line,
                                legendgroup=name, showlegend=False, hoverinfo="skip")
        else:
            fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines+markers", name=label, line=line))
        if p is None:
            continue
        # Дуга и оба луча в log-координатах; масштаб обеих осей одинаков.
        ox = lx.min() + 0.18 * np.ptp(lx)
        oy = intercept + p * ox
        radius = 0.22 * np.ptp(lx)
        alpha = np.arctan(p)
        angles = np.linspace(0, alpha, 40)
        points = list(zip(ox+radius*np.cos(angles), oy+radius*np.sin(angles)))
        path = "M " + " L ".join(f"{x},{y}" for x, y in points)
        shapes = [dict(type="path", path=path, line=dict(color="#fbbf24", width=2)),
                  dict(type="line", x0=ox, y0=oy, x1=ox+radius*2, y1=oy,
                       line=dict(color="#fbbf24", dash="dot")),
                  dict(type="line", x0=ox, y0=oy,
                       x1=ox+radius*2*np.cos(alpha), y1=oy+radius*2*np.sin(alpha),
                       line=dict(color="#fbbf24", width=2))]
        annotations = [dict(x=ox+radius*1.15, y=oy,
                            text=f"α = {np.degrees(alpha):.1f}°<br>tan α ≈ {p:.3f}",
                            showarrow=False, xanchor="left", yanchor="top",
                            font=dict(color="#fbbf24", size=11), bgcolor="#0e1117")]
        angle_options.append(dict(label=name, method="relayout",
                                  args=[dict(shapes=shapes, annotations=annotations)]))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    if angle_options:
        fig.update_layout(**angle_options[0]["args"][0])
        fig.update_layout(margin=dict(l=55, r=20, t=105, b=85),
                          updatemenus=[dict(buttons=angle_options, direction="up",
                                            x=0, y=-0.24, xanchor="left", yanchor="top")])
    return fig


def show_convergence(st, study, title):
    st.markdown(f"**{title}**")
    if study["series"]:
        st.plotly_chart(convergence_figure(study["series"]), width="stretch")
        st.caption("Под графиком — выбор кривой для показа угла. Масштаб log-осей одинаков; tan α ≈ p. Нулевые ошибки исключены.")
        with st.expander("Сетки, ошибки и порядки"):
            st.dataframe([{"Сочетание": name, **row} for name, run in study["series"].items()
                          for row in run["rows"]], hide_index=True)
    for name, message in study["failures"].items():
        st.warning(f"{name}: {message}")


def main():
    import streamlit as st

    st.set_page_config(page_title="Параболическое уравнение", layout="wide")
    st.title("Параболическое уравнение")
    st.latex(r"u_t = a u_{xx} + b u_x + c u + f(x,t),\qquad \alpha u + \beta u_x = g(t)")
    st.caption("Производная на обеих границах направлена вдоль оси x. Nₓ и Nₜ — число интервалов.")

    with st.form("parameters"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Уравнение и область**")
            a = st.number_input("a", value=1.0, min_value=0.000001, format="%.6f")
            b = st.number_input("b", value=0.0)
            c = st.number_input("c", value=-1.0)
            left = st.number_input("Левая граница", value=0.0)
            right = st.number_input("Правая граница", value=float(np.pi / 2), format="%.8f")
            final_time = st.number_input("Конечное время T", value=0.1, min_value=0.000001, format="%.6f")
        with col2:
            st.markdown("**Схема и сетка**")
            scheme = st.selectbox("Схема", ["Все", *SCHEMES])
            boundary = st.selectbox("Аппроксимация граничных условий", ["Все", *BOUNDARIES])
            nx = st.number_input("Nₓ", min_value=3, max_value=10000, value=20, step=1)
            nt = st.number_input("Nₜ", min_value=1, max_value=1000000, value=1000, step=1)
            levels = st.number_input("Число сеток для сравнения", min_value=2, max_value=min(15, nx + 1), value=min(5, nx + 1), step=1)
            st.caption("Nₓ равномерно меняется от исходного значения до удвоенного: h уменьшается до h/2.")
            sigma = st.number_input("Целевая σ для совместного измельчения", min_value=0.000001, value=0.4, format="%.6f")
            error_norm = st.selectbox("Ошибка для графиков сходимости", ["При t = T", "Максимум по всем слоям"])
        with col3:
            st.markdown("**Граничные условия**")
            alpha_left = st.number_input("α слева", value=0.0)
            beta_left = st.number_input("β слева", value=1.0)
            alpha_right = st.number_input("α справа", value=1.0)
            beta_right = st.number_input("β справа", value=0.0)
            st.caption("g(t) слева и справа задаются функциями left_value и right_value ниже.")
        st.markdown("**Функции на Python**")
        st.caption("Доступны np, a, b, c, left, right, final_time. Можно писать def или lambda. Функции initial(x), source(x, t), exact(x, t) должны принимать массив x; константы тоже допустимы.")
        code = st.text_area("initial, source, left_value, right_value, exact", value=DEFAULT_CODE, height=340)
        st.caption("Код выполняется как обычный Python с правами процесса. Используйте собственный доверенный код; интерфейс предназначен для локального запуска.")
        submitted = st.form_submit_button("Рассчитать", type="primary")

    if submitted:
        parameters = dict(a=a, b=b, c=c, left=left, right=right, final_time=final_time,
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
                    selected_combinations(scheme, boundary))
        except Exception as exc:
            st.error(f"Расчёт не выполнен: {type(exc).__name__}: {exc}")

    if "result" not in st.session_state:
        st.info("Задайте параметры и нажмите «Рассчитать». Вариант 8 при b = 0: u* = exp((c−a)t) sin(x).")
        return
    result = st.session_state.result
    if "study" not in result:
        st.info("Нажмите «Рассчитать» для обновлённого сравнения схем.")
        return
    x, t = result["x"], result["t"]
    h, tau = x[1] - x[0], t[1] - t[0]
    st.caption(f"Результаты последнего расчёта: h = {h:.6g}, τ = {tau:.6g}, σ = {result['parameters']['a'] * tau / h**2:.6g}. Изменения формы применяются кнопкой «Рассчитать».")
    import plotly.graph_objects as go

    solution_col, error_col = st.columns(2)
    with solution_col:
        st.markdown("**Решение u(x, t)**")
        fig = solution_animation(x, t, result["runs"], result["exact"])
        # HTML сохраняет frames Plotly; управление целиком внутри браузера.
        st.iframe(fig.to_html(include_plotlyjs=True, full_html=False,
                                    auto_play=False, config=dict(displaylogo=False, responsive=True)),
                        height=500)
        if len(fig.frames) < len(t):
            st.caption(f"Показано {len(fig.frames)} из {len(t)} временных слоёв; ошибки рассчитаны по всем слоям.")
    with error_col:
        st.markdown("**Ошибка по времени: сравнение схем**")
        fig = go.Figure()
        for name, run in result["runs"].items():
            fig.add_trace(go.Scatter(x=t, y=run["error"], mode="lines", name=name,
                                    line=curve_style(run["parameters"])))
        style_figure(fig, "t", "maxᵢ |uᵢ − u*(xᵢ, t)|")
        st.plotly_chart(fig, width="stretch")
        st.caption("Общая сетка h, τ. Цвет — схема; штрих — аппроксимация: 2p1, 3p2, 2p2. Клик по легенде скрывает кривую.")
        for name, message in result["failures"].items():
            st.warning(f"{name}: {message}")

    st.caption(f"Мера ошибки при измельчении: {result['norm']}.")
    with st.columns(2)[0]:
        show_convergence(st, result["study"], "Измельчение h и τ при σ = const")
    st.caption("Используется заданное число сеток от Nₓ до 2Nₓ. Шаги τ подобраны совместно: σ и конечное время T одинаковы для всех пар. Из-за целого числа временных интервалов фактическая σ может быть ниже целевой; её значение приведено в таблице.")



if __name__ == "__main__":
    main()
