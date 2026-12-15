"""Проверки демонстрации курсовой работы по вейвлетам."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from labs import coursework_streamlit as ui


class CourseworkTests(unittest.TestCase):
    def test_report_example_and_error_metrics(self):
        values = ui.sample_function("mixed", np.arange(1024) / 1024)
        result = ui.calculate(values, 32, ui.WAVELETS, ui.STRATEGIES)
        self.assertEqual(len(result["table"]), 44)
        self.assertEqual(len(result["selected"]), 4)
        for row in result["selected"]:
            error = values - row["approximation"]
            self.assertEqual(row["K"], 32)
            self.assertAlmostEqual(row["rmse"], np.linalg.norm(error) / 32)
            self.assertAlmostEqual(row["max_error"], np.max(np.abs(error)))
        best_rms = min(result["selected"], key=lambda row: row["rmse"])
        best_max = min(result["selected"], key=lambda row: row["max_error"])
        self.assertEqual(best_rms["wavelet"], "db2")
        self.assertEqual(best_max["wavelet"], "haar")
        self.assertAlmostEqual(best_rms["rmse"], .03824, places=5)
        self.assertAlmostEqual(best_max["max_error"], .26111, places=5)


@unittest.skipUnless(find_spec("streamlit") and find_spec("plotly"), "Требуются зависимости ui")
class CourseworkAppTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        self.app = AppTest.from_file(str(Path(ui.__file__)), default_timeout=10).run()

    def check_plots(self, count):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.get("plotly_chart")), count)

    def test_live_comparison_and_tabs(self):
        app = self.app
        self.check_plots(1)
        self.assertTrue(any("0,03824" in block.proto.body for block in app.html))
        app.selectbox[0].select("step").run()
        self.assertTrue(any("0,11090" in block.proto.body for block in app.html))
        app.select_slider[0].set_value(1024).run()
        self.assertTrue(any("100 %" in block.proto.body for block in app.html))
        app.session_state["view"] = "Ошибка при разных K"
        app.run()
        self.check_plots(2)
        app.toggle[0].set_value(True).run()
        self.check_plots(2)
        app.session_state["view"] = "Вейвлет-коэффициенты"
        app.run()
        self.check_plots(4)
        app.selectbox[2].select("haar").run()
        self.check_plots(2)

    def test_custom_function_does_not_show_stale_data(self):
        app = self.app
        app.selectbox[0].select("custom").run()
        self.check_plots(0)
        app.button[0].click().run()
        self.check_plots(1)
        app.selectbox[1].select(32).run()
        self.check_plots(0)
        app.button[0].click().run()
        self.check_plots(1)
        app.text_area[0].set_value("def f(x): return np.nan").run()
        self.check_plots(0)
        app.button[0].click().run()
        self.assertIn("NaN", app.error[0].value)
        self.assertFalse(app.get("plotly_chart"))
