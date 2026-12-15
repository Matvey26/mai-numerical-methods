"""Курсовая, тема 8. Запуск: streamlit run labs/coursework_streamlit.py."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coursework_experiment import SIGNALS, STRATEGIES, WAVELETS, experiment, sample_function
from lab5_streamlit import evaluate
from nm.approximation.wavelets import retain_coefficients, wavelet_transform


# Как в записке, тёплые цвета обозначают Хаара, холодные — Добеши.
COLORS = {("haar", "coarse"): "#ffd17a", ("haar", "largest"): "#ff855e",
          ("db2", "coarse"): "#83aaff", ("db2", "largest"): "#33dbc1"}
FORMULAS = {
    "smooth": r"f(x)=\sin(2\pi x)+\tfrac12\cos(6\pi x)",
    "step": r"f(x)=\mathbf{1}_{[0.2,\,0.65)}(x)",
    "mixed": r"f(x)=\sin(2\pi x)+\tfrac12\cos(6\pi x)+\mathbf{1}_{[0.2,\,0.65)}(x)",
}
STYLE = """
<style>
[data-testid="stMainBlockContainer"] {padding-top:4.2rem;padding-bottom:2rem}
.wave-title {font-weight:750;font-size:clamp(24px,2.4vw,36px);letter-spacing:-.035em;line-height:1.18}
.wave-kicker {font-size:11px;font-weight:680;letter-spacing:.14em;text-transform:uppercase;
              color:inherit;opacity:.74;margin-bottom:6px}
.wave-panel {background:#121a25;color:#f0f5fc;padding:18px 19px;border-radius:14px;
             border:1px solid #273445;font-size:14px}
.wave-panel .wave-kicker {color:#92eadf;opacity:1}
.wave-panel .wave-share {font-size:27px;font-weight:650;letter-spacing:-.03em}
.wave-panel .wave-track {background:#304052;border-radius:4px;height:5px;margin:10px 0 18px}
.wave-panel .wave-track div {background:#4bdbbe;height:100%;border-radius:4px;min-width:1px}
.wave-panel table {width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.wave-panel td,.wave-panel th {padding:9px 2px;border:none;border-bottom:1px solid #2d3847;
                               text-align:right;font-size:13px}
.wave-panel th {color:#b7c5d7;font-weight:500}
.wave-panel td:first-child,.wave-panel th:first-child {text-align:left}
.wave-panel .wave-min {color:#63ebcf;font-weight:700}
.wave-panel small {display:block;margin-top:11px;color:#b8c5d6;line-height:1.45;font-size:12px}
</style>
"""


def calculate(values, count, wavelets, strategies):
    size = len(values)
    counts = [2**level for level in range(size.bit_length())]
    rows = experiment(values, counts, wavelets, strategies)
    selected = [row for row in rows if row["K"] == count]
    table = [{key: value for key, value in row.items() if key != "approximation"}
             for row in rows]
    return dict(x=np.arange(size)/size, values=values, selected=selected, table=table)


def label(row):
    return WAVELETS[row["wavelet"]] + " · " + STRATEGIES[row["strategy"]].lower()


def color(row):
    return COLORS[row["wavelet"], row["strategy"]]


def trace_style(row):
    return dict(name=label(row), legendgroup=label(row),
                line=dict(color=color(row), width=1.8,
                          dash="dash" if row["strategy"] == "coarse" else "solid"))


def format_error(value):
    return (f"{value:.2e}" if 0 < value < 1e-4 or value >= 1e4 else f"{value:.5f}").replace(".", ",")


def comparison_panel(result):
    rows = result["selected"]
    size, count = len(result["x"]), rows[0]["K"]
    share = 100 * count / size
    share_text = f"{share:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    metrics = ("rmse", "max_error")
    minima = {m: min(r[m] for r in rows) for m in metrics}
    # Не присуждаем победу из-за различий на уровне округления при полном синтезе.
    tol = 64 * np.finfo(float).eps * np.max(np.abs(result["values"]))
    lines = []
    for row in rows:
        cells = []
        for m in metrics:
            best = len(rows) > 1 and row[m] <= minima[m] + tol
            cells.append(f'<td class="{"wave-min" if best else ""}">{format_error(row[m])}</td>')
        lines.append(f'<tr><td><span style="color:{color(row)}">●</span> {label(row)}</td>'
                     + "".join(cells) + "</tr>")
    note = "Зелёным выделен минимум в каждом столбце." if len(rows) > 1 else ""
    if count == size:
        note = "Сохранены все коэффициенты. Остаточная ошибка связана с округлением."
    return f"""
    <div class="wave-panel">
      <div class="wave-kicker">Сохранено коэффициентов</div>
      <div class="wave-share">{count} из {size} &nbsp;·&nbsp; {share_text} %</div>
      <div class="wave-track"><div style="width:{share}%"></div></div>
      <table><thead><tr><th>Базис и отбор</th><th>RMSE</th><th>Макс. ошибка</th></tr></thead>
      <tbody>{''.join(lines)}</tbody></table>
      <small>{note} RMSE учитывает все узлы, максимум показывает ошибку в худшем узле.</small>
    </div>"""


def chart_style(fig, height):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#101721", plot_bgcolor="#101721",
                      font=dict(size=12, color="#dce6f1"), height=height,
                      margin=dict(l=58, r=24, t=92, b=48), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.035, yanchor="bottom", font_size=11))
    fig.update_xaxes(gridcolor="#253242", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#253242", zeroline=False, automargin=True)
    return fig


def recovery_figure(result, bounds=None):
    from plotly.subplots import make_subplots

    x, values = result["x"], result["values"]
    # Считаем пределы осей по видимым узлам, чтобы скачок занимал весь график.
    view = slice(None)
    if bounds:
        view = slice(max(0, x.searchsorted(bounds[0])-1), x.searchsorted(bounds[1])+1)
        x, values = x[view], values[view]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.66, .34], vertical_spacing=.08)
    fig.add_scatter(x=x, y=values, name="Исходная функция", mode="lines",
                    line=dict(color="#f4f6ff", width=3), row=1, col=1)
    for row in result["selected"]:
        curve = row["approximation"][view]
        fig.add_scatter(x=x, y=curve, mode="lines", **trace_style(row), row=1, col=1)
        fig.add_scatter(x=x, y=np.abs(values-curve), mode="lines", showlegend=False,
                        **trace_style(row), row=2, col=1)
    chart_style(fig, 460)
    fig.update_yaxes(title_text="f(x)", row=1, col=1)
    fig.update_yaxes(title_text="|ошибка|", rangemode="tozero", exponentformat="power", row=2, col=1)
    fig.update_xaxes(title_text="x", row=2, col=1)
    if bounds:
        fig.update_xaxes(range=bounds)
        fig.update_traces(mode="lines+markers", marker_size=4)
    return fig


def error_figure(result, metric, logarithmic, include_full=True):
    import plotly.graph_objects as go

    fig = go.Figure()
    table = [r for r in result["table"] if include_full or r["K"] < len(result["x"])]
    for row in result["selected"]:
        series = [r for r in table if r["wavelet"] == row["wavelet"]
                  and r["strategy"] == row["strategy"]]
        fig.add_scatter(x=[r["K"] for r in series],
                        y=[None if logarithmic and r[metric] == 0 else r[metric] for r in series],
                        mode="lines+markers", marker_size=[10 if r["K"] == row["K"] else 6 for r in series],
                        **trace_style(row))
    chart_style(fig, 390)
    fig.update_xaxes(type="log", tickmode="array", tickvals=sorted({r["K"] for r in table}),
                     title_text="Число коэффициентов K")
    fig.update_yaxes(type="log" if logarithmic else "linear", exponentformat="power",
                     title_text="RMSE" if metric == "rmse" else "Максимальная ошибка")
    return fig


def show_coefficients(st, result):
    import plotly.graph_objects as go

    size = len(result["x"])
    limit = size
    if size > 64 and not st.toggle("Показать все N позиций"):
        limit = 64
    st.caption(f"Показано позиций — {limit} из {size}. Высота столбца равна модулю коэффициента. "
               "Индекс 0 отвечает за среднее, за ним идут детали от крупных масштабов к мелким. "
               "RMSE вычисляется по всем отброшенным коэффициентам.")
    cols = st.columns(min(2, len(result["selected"])))
    for i, row in enumerate(result["selected"]):
        coeff = wavelet_transform(result["values"], row["wavelet"])
        kept = retain_coefficients(coeff, row["K"], row["strategy"])
        fig = go.Figure()
        for name, samples, shade in [("Оставлены", kept, color(row)), ("Отброшены", coeff-kept, "#8794ab")]:
            idx = np.flatnonzero(samples[:limit])
            fig.add_bar(x=idx, y=np.abs(samples[idx]), name=name, marker_color=shade,
                        width=.88,
                        customdata=samples[idx], hovertemplate="c[%{x}] = %{customdata:.6g}<extra>%{fullData.name}</extra>")
        chart_style(fig, 265)
        fig.update_layout(margin_t=48, barmode="overlay", bargap=0, hovermode="closest")
        fig.update_xaxes(range=[-.5, limit-.5], title_text="Индекс коэффициента")
        fig.update_yaxes(title_text="|c|")
        with cols[i % 2]:
            st.markdown(f"**{label(row)}**")
            st.plotly_chart(fig, width="stretch", theme=None, key=f"coeff_{i}")
            st.caption("RMSE по отброшенным коэффициентам — "
                       + format_error(np.linalg.norm(coeff-kept)/np.sqrt(len(coeff))))
    st.latex(r"\mathrm{RMSE}^2=\frac{1}{N}\sum_{i\,\text{отброшен}}|c_i|^2")
    st.caption("Ортонормальное преобразование сохраняет сумму квадратов. Поэтому в одном базисе "
               "отбор K наибольших модулей минимизирует RMSE. Для максимальной ошибки такой гарантии нет.")


def show_results(st, result, signal):
    reconstruction, accuracy, coefficients = st.tabs(
        ["Восстановление", "Ошибка при разных K", "Вейвлет-коэффициенты"], key="view", on_change="rerun")
    if reconstruction.open:
        with reconstruction:
            plot, details = st.columns([1.65, 1])
            bounds = None
            with details:
                st.html(comparison_panel(result))
                if signal in ("step", "mixed"):
                    section = st.segmented_control("Участок графика", ["Весь интервал", "x ≈ 0,2", "x ≈ 0,65"],
                                                   default="Весь интервал", required=True)
                    if section != "Весь интервал":
                        center = .2 if section == "x ≈ 0,2" else .65
                        span = max(.035, 4/len(result["x"]))
                        bounds = (center-span, center+span)
                st.caption("Нажмите на название кривой, чтобы скрыть её на обоих графиках. "
                           "Для увеличения выделите область мышью.")
            with plot:
                st.plotly_chart(recovery_figure(result, bounds), width="stretch", theme=None)
    if accuracy.open:
        with accuracy:
            scale, full = st.columns(2)
            log = scale.toggle("Логарифмическая шкала ошибки")
            include_full = not log or full.toggle("Показать полное восстановление (K = N)",
                                                  value=result["selected"][0]["K"] == len(result["x"]))
            if log:
                st.caption("При K = N остаётся лишь ошибка округления, из-за которой остальные точки "
                           "могут сливаться. Нулевые ошибки в логарифмическом масштабе пропущены.")
            else:
                st.caption("Крупная точка отмечает выбранное K. Для сравнения малых ошибок "
                           "включите логарифмическую шкалу.")
            for col, metric in zip(st.columns(2), ("rmse", "max_error")):
                with col:
                    st.plotly_chart(error_figure(result, metric, log, include_full), width="stretch", theme=None)
            with st.expander("Таблица ошибок для всех K"):
                st.dataframe([{"Базис": WAVELETS[r["wavelet"]], "Отбор": STRATEGIES[r["strategy"]],
                               "K": r["K"], "Доля": r["fraction"], "RMSE": r["rmse"],
                               "Максимальная ошибка": r["max_error"]} for r in result["table"]],
                             hide_index=True, column_config={name: st.column_config.NumberColumn(format="%.6g")
                                                            for name in ("RMSE", "Максимальная ошибка")})
    if coefficients.open:
        with coefficients:
            show_coefficients(st, result)
    with st.expander("Как устроен эксперимент"):
        st.markdown("Берём **N** значений функции на периодической сетке $x_j=j/N$ на $[0,1)$. "
                    "Раскладываем их в выбранном базисе, сохраняем **K** коэффициентов, "
                    "остальные обнуляем и восстанавливаем значения в тех же узлах.")
        st.markdown("**По масштабу** сохраняем первые K позиций от крупных масштабов к мелким. "
                    "**По модулю** берём K самых больших по абсолютной величине коэффициентов со всех уровней.")
        st.latex(r"e_j=f(x_j)-\widetilde f_j,\qquad \mathrm{RMSE}=\sqrt{\frac1N\sum_j e_j^2},"
                 r"\qquad E_\infty=\max_j|e_j|")
        st.caption("Доля K/N показывает число сохранённых позиций. Для хранения произвольного набора "
                   "нужны ещё и индексы. Точность между узлами сетки здесь не оценивается.")


def custom_values(st, x):
    # Не исполняем пользовательский код повторно при переключении графиков.
    code = st.text_area("Функция на Python", value="def f(x):\n    return np.sin(2*np.pi*x)")
    st.caption("Доступен NumPy (np). Запускайте только доверенный код на своём компьютере.")
    if st.button("Вычислить функцию", type="primary"):
        st.session_state.pop("custom_samples", None)
        namespace = {"np": np}
        exec(compile(code, "<функция>", "exec"), namespace)
        if not callable(namespace.get("f")):
            raise ValueError("Определите функцию f(x).")
        st.session_state.custom_samples = (code, evaluate(namespace["f"], x))
    cached = st.session_state.get("custom_samples")
    if cached is None or cached[0] != code or len(cached[1]) != len(x):
        st.info("Нажмите «Вычислить функцию», чтобы получить значения на выбранной сетке.")
        return None
    return cached[1]


def main():
    import streamlit as st

    st.set_page_config(page_title="Вейвлет-аппроксимация", layout="wide")
    st.html(STYLE)
    heading, formula = st.columns([1, 1])
    with heading:
        st.html('<div class="wave-kicker">Курсовая работа &nbsp; / &nbsp; Тема 8</div>'
                '<div class="wave-title">Вейвлет-аппроксимация</div>')
    fn, grid, wavelet, rule, keep = st.columns([1.2, .8, 1, 1.1, 1.6])
    signal = fn.selectbox("Функция", [*SIGNALS, "custom"], index=2,
                          format_func=lambda s: SIGNALS.get(s, "Своя функция"))
    size = grid.selectbox("Узлы N", [2**i for i in range(5, 13)], index=5)
    basis = wavelet.selectbox("Вейвлет", ["all", *WAVELETS], format_func=lambda s: WAVELETS.get(s, "Все"))
    strategy = rule.selectbox("Отбор коэффициентов", ["all", *STRATEGIES],
                              format_func=lambda s: STRATEGIES.get(s, "Все"))
    choices = [2**i for i in range(size.bit_length())]
    count = keep.select_slider("Оставить K коэффициентов", options=choices, value=32)
    try:
        x = np.arange(size) / size
        if signal == "custom":
            values = custom_values(st, x)
            if values is None:
                return
        else:
            formula.latex(FORMULAS[signal])
            values = sample_function(signal, x)
        result = calculate(values, count, WAVELETS if basis == "all" else [basis],
                           STRATEGIES if strategy == "all" else [strategy])
    except Exception as exc:
        st.error(f"Расчёт не выполнен. {exc}")
        return
    show_results(st, result, signal)


if __name__ == "__main__":
    main()
