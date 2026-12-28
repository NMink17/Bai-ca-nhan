import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from app import MainWindow


class TestDeviceControlApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow(auto_start_monitor=False)

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_initial_state(self) -> None:
        dash = self.window.dashboard_page
        self.assertEqual(len(self.window.device_cards), 3)
        self.assertEqual(self.window.active_count(), 0)
        self.assertIn("0 / 3", self.window.lbl_summary.text())
        self.assertIn("0 / 3", self.window.lbl_header_devices.text())

        # Kiểm tra cả 3 cột đều tồn tại và hiển thị trên cùng màn hình
        self.window.show()
        self.app.processEvents()
        self.assertTrue(dash.col_devices.isVisible())
        self.assertTrue(dash.col_weather.isVisible())
        self.assertTrue(dash.col_chart.isVisible())

        names = " ".join(card.device_name for card in self.window.device_cards.values())
        self.assertIn("Đèn", names)
        self.assertIn("Quạt", names)
        self.assertIn("Điều hòa", names.replace("điều hòa", "Điều hòa"))

        for card in self.window.device_cards.values():
            self.assertFalse(card.is_on)
            self.assertFalse(card.toggle_switch.isChecked())
            self.assertTrue(card.btn_on.isEnabled())
            self.assertFalse(card.btn_off.isEnabled())

    def test_on_off_buttons_device_1(self) -> None:
        card1 = self.window.device_cards[1]

        card1.btn_on.click()
        self.assertTrue(card1.is_on)
        self.assertTrue(card1.toggle_switch.isChecked())
        self.assertFalse(card1.btn_on.isEnabled())
        self.assertTrue(card1.btn_off.isEnabled())
        self.assertEqual(self.window.active_count(), 1)
        self.assertIn("1 / 3", self.window.lbl_summary.text())
        self.assertIn("1 / 3", self.window.lbl_header_devices.text())
        self.assertIn("DEV1=1", self.window.log_view.toPlainText())

        card1.btn_off.click()
        self.assertFalse(card1.is_on)
        self.assertFalse(card1.toggle_switch.isChecked())
        self.assertEqual(self.window.active_count(), 0)
        self.assertIn("0 / 3", self.window.lbl_summary.text())
        self.assertIn("0 / 3", self.window.lbl_header_devices.text())
        self.assertIn("DEV1=0", self.window.log_view.toPlainText())

    def test_toggle_switch_devices_2_and_3(self) -> None:
        card2 = self.window.device_cards[2]
        card3 = self.window.device_cards[3]

        card2.toggle_switch.click()
        card3.toggle_switch.click()

        self.assertTrue(card2.is_on)
        self.assertTrue(card3.is_on)
        self.assertEqual(self.window.active_count(), 2)
        self.assertIn("2 / 3", self.window.lbl_summary.text())
        self.assertEqual(
            self.window.get_device_states(),
            {1: False, 2: True, 3: True},
        )

    def test_all_on_and_all_off(self) -> None:
        self.window.btn_all_on.click()
        self.assertEqual(self.window.active_count(), 3)
        self.assertIn("3 / 3", self.window.lbl_summary.text())
        self.assertTrue(all(self.window.get_device_states().values()))

        self.window.btn_all_off.click()
        self.assertEqual(self.window.active_count(), 0)
        self.assertIn("0 / 3", self.window.lbl_summary.text())
        self.assertFalse(any(self.window.get_device_states().values()))

    def test_clear_log(self) -> None:
        self.window.device_cards[3].btn_on.click()
        self.assertNotEqual(self.window.log_view.toPlainText().strip(), "")

        self.window.btn_clear_log.click()
        self.assertEqual(self.window.log_view.toPlainText(), "")

    def test_navigation_and_shortcuts(self) -> None:
        self.assertEqual(self.window.stacked_widget.currentIndex(), 0)
        self.assertEqual(len(self.window._shortcuts), 3)
        self.assertTrue(all(s.isEnabled() for s in self.window._shortcuts))

        self.window.nav_buttons[1].click()
        self.assertEqual(self.window.stacked_widget.currentIndex(), 1)
        self.assertFalse(any(s.isEnabled() for s in self.window._shortcuts))

        self.window.nav_buttons[0].click()
        self.assertEqual(self.window.stacked_widget.currentIndex(), 0)
        self.assertTrue(all(s.isEnabled() for s in self.window._shortcuts))

    def test_weather_column_and_realtime_chart(self) -> None:
        dash = self.window.dashboard_page
        self.assertEqual(dash.combo_chart.currentIndex(), 0)
        self.assertEqual(len(dash._temps), 20)
        self.assertEqual(len(dash.canvas.fig.axes), 2)

        dash.step_once()
        self.assertEqual(len(dash._temps), 21)
        self.assertIn("°C", dash.card_temp.lbl_value.text())
        self.assertIn("%", dash.card_hum.lbl_value.text())
        self.assertIn("hPa", dash.card_pres.lbl_value.text())
        self.assertNotEqual(dash.card_cond.lbl_value.text().strip(), "--")
        self.assertNotEqual(dash.lbl_advisory.text().strip(), "")

        dash.btn_toggle_stream.click()
        self.assertTrue(dash.is_running())
        dash.btn_toggle_stream.click()
        self.assertFalse(dash.is_running())

    def test_chart_modes_and_csv_roundtrip(self) -> None:
        dash = self.window.dashboard_page

        for chart_idx in range(dash.combo_chart.count()):
            dash.combo_chart.setCurrentIndex(chart_idx)
            self.app.processEvents()
            self.assertGreater(len(dash.canvas.fig.axes), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "sample_env.csv")
            self.window.data_store.save_csv(csv_path)
            dash.combo_chart.setCurrentIndex(1)
            self.window.data_store.load_csv(csv_path)
            self.app.processEvents()
            self.assertIn("sample_env.csv", dash.lbl_chart_source.text())
            self.assertEqual(len(self.window.data_store.df), 240)

    def test_ml_page_training_end_to_end(self) -> None:
        ml = self.window.ml_page
        self.window.switch_page(1)
        ml.spin_epochs.setValue(8)
        ml.spin_hidden.setValue(16)
        ml.spin_lookback.setValue(8)
        ml.spin_horizon.setValue(10)

        ml.start_training()
        self.assertIsNotNone(ml.worker)
        ml.worker.wait(20000)
        self.app.processEvents()

        self.assertEqual(ml.metrics_table.rowCount(), 3)
        self.assertEqual(ml.progress_bar.value(), 100)
        self.assertSetEqual(set(ml.last_results.keys()), {"ridge", "random_forest", "lstm"})
        self.assertEqual(len(ml.canvas.fig.axes), 2)


if __name__ == "__main__":
    unittest.main()
