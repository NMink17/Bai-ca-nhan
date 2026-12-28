from collections import deque
from datetime import datetime
from typing import Deque, Dict

import numpy as np
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from data_manager import EnvironmentDataStore, RealtimeSimulator, get_column_label
from widgets import DeviceCard, MetricCard, MplCanvas

MAX_POINTS = 40

DEFAULT_DEVICES = [
    (1, "Đèn", "", "light"),
    (2, "Quạt", "", "fan"),
    (3, "Điều hòa", "", "ac"),
]


class DashboardPage(QWidget):
    """Giao diện Dashboard 3 cột: 3 nút thiết bị | Thời tiết & Độ ẩm | Biểu đồ trực quan."""

    active_count_changed = pyqtSignal(int)

    def __init__(
        self,
        data_store: EnvironmentDataStore,
        parent=None,
        auto_start: bool = True,
    ):
        super().__init__(parent)
        self.data_store = data_store
        self.device_cards: Dict[int, DeviceCard] = {}

        self.simulator = RealtimeSimulator(seed=101)
        self._labels: Deque[str] = deque(maxlen=MAX_POINTS)
        self._temps: Deque[float] = deque(maxlen=MAX_POINTS)
        self._hums: Deque[float] = deque(maxlen=MAX_POINTS)
        self._latest = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step_once)

        self.data_store.data_changed.connect(self._on_data_store_changed)

        self._build_ui()
        self._apply_theme()
        self._update_summary()
        self._seed_initial_data()

        if auto_start:
            self.start_stream()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self.col_devices = self._build_devices_column()
        self.col_weather = self._build_weather_column()
        self.col_chart = self._build_chart_column()

        root.addWidget(self.col_devices, 10)
        root.addWidget(self.col_weather, 9)
        root.addWidget(self.col_chart, 21)

    # ------------------------------------------------------------------
    # Cột 1: Điều khiển 3 thiết bị
    # ------------------------------------------------------------------
    def _build_devices_column(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("ColumnCard")
        panel.setMinimumWidth(250)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        lbl_title = QLabel("Thiết bị", panel)
        lbl_title.setObjectName("ColumnTitle")
        head_row.addWidget(lbl_title, 1)

        self.lbl_summary = QLabel("0 / 3", panel)
        self.lbl_summary.setObjectName("MutedMeta")
        self.lbl_summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head_row.addWidget(self.lbl_summary)
        layout.addLayout(head_row)

        # Quick action buttons
        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)

        self.btn_all_on = QPushButton("Bật hết", panel)
        self.btn_all_on.setObjectName("BtnSecondary")
        self.btn_all_on.setCursor(Qt.PointingHandCursor)
        self.btn_all_on.setMinimumHeight(28)
        self.btn_all_on.clicked.connect(lambda: self.set_all_devices(True))
        quick_row.addWidget(self.btn_all_on, 1)

        self.btn_all_off = QPushButton("Tắt hết", panel)
        self.btn_all_off.setObjectName("BtnSecondary")
        self.btn_all_off.setCursor(Qt.PointingHandCursor)
        self.btn_all_off.setMinimumHeight(28)
        self.btn_all_off.clicked.connect(lambda: self.set_all_devices(False))
        quick_row.addWidget(self.btn_all_off, 1)
        layout.addLayout(quick_row)

        # 3 Device Cards
        for device_id, name, subtitle, icon_type in DEFAULT_DEVICES:
            card = DeviceCard(
                device_id,
                name,
                subtitle,
                icon_type,
                panel,
                compact=True,
            )
            card.state_changed.connect(self.on_device_state_changed)
            self.device_cards[device_id] = card
            layout.addWidget(card)

        layout.addStretch(1)

        # Activity Log
        log_head = QHBoxLayout()
        lbl_log = QLabel("Nhật ký", panel)
        lbl_log.setObjectName("SubSectionTitle")
        log_head.addWidget(lbl_log)
        log_head.addStretch(1)

        self.btn_clear_log = QPushButton("Xóa", panel)
        self.btn_clear_log.setObjectName("BtnTiny")
        self.btn_clear_log.setCursor(Qt.PointingHandCursor)
        self.btn_clear_log.clicked.connect(self.clear_log)
        log_head.addWidget(self.btn_clear_log)
        layout.addLayout(log_head)

        self.log_view = QPlainTextEdit(panel)
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(90)
        self.log_view.setMaximumHeight(140)
        log_font = QFont("Consolas", 8)
        log_font.setPointSizeF(8.5)
        log_font.setStyleHint(QFont.Monospace)
        self.log_view.setFont(log_font)
        layout.addWidget(self.log_view)

        return panel

    # ------------------------------------------------------------------
    # Cột 2: Môi trường
    # ------------------------------------------------------------------
    def _build_weather_column(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("ColumnCard")
        panel.setMinimumWidth(230)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        lbl_title = QLabel("Môi trường", panel)
        lbl_title.setObjectName("ColumnTitle")
        head_row.addWidget(lbl_title, 1)

        self.lbl_stream_status = QLabel("● Dừng", panel)
        self.lbl_stream_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head_row.addWidget(self.lbl_stream_status)
        layout.addLayout(head_row)

        # Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)

        self.combo_interval = QComboBox(panel)
        self.combo_interval.addItem("0.5s", 500)
        self.combo_interval.addItem("1.0s", 1000)
        self.combo_interval.addItem("2.0s", 2000)
        self.combo_interval.setCurrentIndex(1)
        self.combo_interval.setMinimumHeight(28)
        self.combo_interval.setMinimumWidth(62)
        self.combo_interval.setToolTip("Chu kỳ cập nhật")
        self.combo_interval.currentIndexChanged.connect(self._on_interval_changed)
        ctrl_row.addWidget(self.combo_interval)

        self.btn_toggle_stream = QPushButton("Chạy", panel)
        self.btn_toggle_stream.setObjectName("BtnSecondary")
        self.btn_toggle_stream.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_stream.setMinimumHeight(28)
        self.btn_toggle_stream.clicked.connect(self.toggle_stream)
        ctrl_row.addWidget(self.btn_toggle_stream, 1)

        self.btn_reset = QPushButton("Đặt lại", panel)
        self.btn_reset.setObjectName("BtnSecondary")
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.setMinimumHeight(28)
        self.btn_reset.clicked.connect(self.reset_stream)
        ctrl_row.addWidget(self.btn_reset)
        layout.addLayout(ctrl_row)

        # 4 Compact Metric Cards
        self.card_temp = MetricCard("Nhiệt độ", "-- °C", "", "#18181B", panel, compact=True)
        self.card_hum = MetricCard("Độ ẩm", "-- %", "", "#18181B", panel, compact=True)
        self.card_pres = MetricCard("Áp suất", "-- hPa", "", "#18181B", panel, compact=True)
        self.card_cond = MetricCard("Thời tiết", "--", "", "#18181B", panel, compact=True)

        for card in (self.card_temp, self.card_hum, self.card_pres, self.card_cond):
            layout.addWidget(card)

        layout.addStretch(1)

        # Simple status note
        note_box = QFrame(panel)
        note_box.setObjectName("NoteBox")
        note_layout = QVBoxLayout(note_box)
        note_layout.setContentsMargins(8, 7, 8, 7)
        note_layout.setSpacing(2)

        self.lbl_advisory = QLabel("Ổn định", note_box)
        self.lbl_advisory.setWordWrap(True)
        self.lbl_advisory.setStyleSheet("color: #27272A; font-size: 12px;")
        note_layout.addWidget(self.lbl_advisory)

        self.lbl_last_update = QLabel("--", note_box)
        self.lbl_last_update.setStyleSheet("color: #71717A; font-size: 10.5px;")
        note_layout.addWidget(self.lbl_last_update)

        layout.addWidget(note_box)
        return panel

    # ------------------------------------------------------------------
    # Cột 3: Biểu đồ
    # ------------------------------------------------------------------
    def _build_chart_column(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("ColumnCard")
        panel.setMinimumWidth(440)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        lbl_title = QLabel("Biểu đồ", panel)
        lbl_title.setObjectName("ColumnTitle")
        head_row.addWidget(lbl_title, 1)

        self.lbl_chart_source = QLabel("Trực tuyến", panel)
        self.lbl_chart_source.setObjectName("MutedMeta")
        head_row.addWidget(self.lbl_chart_source)
        layout.addLayout(head_row)

        # Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)

        self.combo_chart = QComboBox(panel)
        self.combo_chart.addItems(
            [
                "Trực tuyến",
                "CSV / Mẫu",
                "Tương quan",
                "Phân bố",
            ]
        )
        self.combo_chart.setMinimumHeight(28)
        self.combo_chart.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_chart.currentIndexChanged.connect(self._on_chart_mode_changed)
        ctrl_row.addWidget(self.combo_chart, 1)

        self.btn_load_csv = QPushButton("Mở CSV", panel)
        self.btn_load_csv.setObjectName("BtnSecondary")
        self.btn_load_csv.setCursor(Qt.PointingHandCursor)
        self.btn_load_csv.setMinimumHeight(28)
        self.btn_load_csv.clicked.connect(self._on_load_csv)
        ctrl_row.addWidget(self.btn_load_csv)

        self.btn_regen = QPushButton("Mẫu mới", panel)
        self.btn_regen.setObjectName("BtnSecondary")
        self.btn_regen.setCursor(Qt.PointingHandCursor)
        self.btn_regen.setMinimumHeight(28)
        self.btn_regen.clicked.connect(self._on_regen_sample)
        ctrl_row.addWidget(self.btn_regen)

        self.btn_export_csv = QPushButton("Lưu CSV", panel)
        self.btn_export_csv.setObjectName("BtnSecondary")
        self.btn_export_csv.setCursor(Qt.PointingHandCursor)
        self.btn_export_csv.setMinimumHeight(28)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        ctrl_row.addWidget(self.btn_export_csv)
        layout.addLayout(ctrl_row)

        # Chart Container
        chart_box = QFrame(panel)
        chart_box.setObjectName("ChartFrame")
        chart_layout = QVBoxLayout(chart_box)
        chart_layout.setContentsMargins(4, 2, 4, 4)
        chart_layout.setSpacing(2)

        self.canvas = MplCanvas(width=6.4, height=4.8, dpi=100, parent=chart_box)
        self.toolbar = NavigationToolbar2QT(self.canvas, chart_box)
        self.toolbar.setMaximumHeight(26)
        self.toolbar.setStyleSheet("background-color: #FFFFFF; border: none;")
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas, 1)
        layout.addWidget(chart_box, 1)

        # Bottom summary stats strip
        stats_bar = QFrame(panel)
        stats_bar.setObjectName("StatsStrip")
        sb_layout = QHBoxLayout(stats_bar)
        sb_layout.setContentsMargins(10, 5, 10, 5)

        self.lbl_chart_stats = QLabel("--", stats_bar)
        self.lbl_chart_stats.setStyleSheet("color: #52525B; font-size: 11px;")
        self.lbl_chart_stats.setWordWrap(True)
        sb_layout.addWidget(self.lbl_chart_stats)
        layout.addWidget(stats_bar)

        return panel

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------
    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QFrame#ColumnCard {
                background-color: #FFFFFF;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
            }
            QFrame#NoteBox, QFrame#StatsStrip {
                background-color: #FAFAFA;
                border: 1px solid #E4E4E7;
                border-radius: 4px;
            }
            QFrame#ChartFrame {
                background-color: #FFFFFF;
                border: 1px solid #E4E4E7;
                border-radius: 4px;
            }
            QLabel#ColumnTitle {
                color: #18181B;
                font-size: 13.5px;
                font-weight: 700;
            }
            QLabel#SubSectionTitle {
                color: #3F3F46;
                font-size: 12px;
                font-weight: 600;
            }
            QLabel#MutedMeta {
                color: #71717A;
                font-size: 11.5px;
            }
            QComboBox {
                background-color: #FFFFFF;
                color: #18181B;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 12px;
            }
            QComboBox:hover {
                border-color: #A1A1AA;
            }
            QPushButton#BtnSecondary {
                background-color: #F4F4F5;
                color: #18181B;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 500;
                padding: 3px 10px;
            }
            QPushButton#BtnSecondary:hover {
                background-color: #E4E4E7;
            }
            QPushButton#BtnSecondary:pressed {
                background-color: #D4D4D8;
            }
            QPushButton#BtnTiny {
                background-color: #FFFFFF;
                color: #52525B;
                border: 1px solid #D4D4D8;
                border-radius: 3px;
                font-size: 11px;
                padding: 1px 8px;
            }
            QPushButton#BtnTiny:hover {
                background-color: #F4F4F5;
                color: #18181B;
            }
            QPlainTextEdit#LogView {
                background-color: #FAFAFA;
                color: #27272A;
                border: 1px solid #E4E4E7;
                border-radius: 4px;
                padding: 4px;
            }
            """
        )
        self._update_status_badge(False)

    # ------------------------------------------------------------------
    # Device control methods (Cột 1)
    # ------------------------------------------------------------------
    def active_count(self) -> int:
        return sum(1 for card in self.device_cards.values() if card.is_on)

    def get_device_states(self) -> Dict[int, bool]:
        return {device_id: card.is_on for device_id, card in self.device_cards.items()}

    def set_all_devices(self, state: bool) -> None:
        for card in self.device_cards.values():
            card.set_state(state)

    def clear_log(self) -> None:
        self.log_view.clear()

    def _update_summary(self) -> None:
        count = self.active_count()
        total = len(self.device_cards)
        self.lbl_summary.setText(f"{count} / {total}")
        color = "#15803D" if count > 0 else "#71717A"
        self.lbl_summary.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: 600;"
        )
        self.active_count_changed.emit(count)

    def on_device_state_changed(self, device_id: int, is_on: bool) -> None:
        self._update_summary()
        card = self.device_cards[device_id]
        state_text = "BẬT" if is_on else "TẮT"
        cmd = self.send_device_command(device_id, is_on)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendPlainText(
            f"[{timestamp}] {card.device_name}: {state_text} ({cmd})"
        )
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def send_device_command(self, device_id: int, is_on: bool) -> str:
        """Điểm mở rộng để gửi lệnh điều khiển tới phần cứng (Serial/ESP32/MQTT)."""
        return f"DEV{device_id}={1 if is_on else 0}"

    # ------------------------------------------------------------------
    # Realtime weather methods (Cột 2)
    # ------------------------------------------------------------------
    def _update_status_badge(self, running: bool) -> None:
        if running:
            self.lbl_stream_status.setText("● Chạy")
            self.lbl_stream_status.setStyleSheet(
                "color: #15803D; font-size: 11.5px; font-weight: 600;"
            )
            self.btn_toggle_stream.setText("Dừng")
        else:
            self.lbl_stream_status.setText("● Dừng")
            self.lbl_stream_status.setStyleSheet(
                "color: #71717A; font-size: 11.5px; font-weight: 500;"
            )
            self.btn_toggle_stream.setText("Chạy")

    def _seed_initial_data(self) -> None:
        self._labels.clear()
        self._temps.clear()
        self._hums.clear()
        self.simulator.reset()
        for _ in range(20):
            sample = self.simulator.step()
            self._labels.append(f"t-{20 - len(self._labels)}")
            self._temps.append(sample["temperature"])
            self._hums.append(sample["humidity"])
            self._latest = sample
        self._update_weather_cards()
        if self.combo_chart.currentIndex() == 0:
            self.render_chart()

    def is_running(self) -> bool:
        return self.timer.isActive()

    def start_stream(self) -> None:
        interval = int(self.combo_interval.currentData())
        self.timer.start(interval)
        self._update_status_badge(True)

    def stop_stream(self) -> None:
        self.timer.stop()
        self._update_status_badge(False)

    def toggle_stream(self) -> None:
        if self.timer.isActive():
            self.stop_stream()
        else:
            self.start_stream()

    def reset_stream(self) -> None:
        self._seed_initial_data()

    def _on_interval_changed(self) -> None:
        if self.timer.isActive():
            self.timer.start(int(self.combo_interval.currentData()))

    def step_once(self) -> None:
        sample = self.simulator.step()
        self._labels.append(sample["time_str"])
        self._temps.append(sample["temperature"])
        self._hums.append(sample["humidity"])
        self._latest = sample
        self._update_weather_cards()
        if self.combo_chart.currentIndex() == 0:
            self.render_chart()

    def _update_weather_cards(self) -> None:
        if not self._latest:
            return
        temp = self._latest["temperature"]
        hum = self._latest["humidity"]
        pres = self._latest["pressure"]
        cond = self._latest["condition"]
        feels = self._latest["feels_like"]

        temp_accent = "#B91C1C" if temp >= 33.0 else "#18181B"
        temp_note = "Cao" if temp >= 33.0 else ""
        self.card_temp.set_data(f"{temp:.1f} °C", temp_note, temp_accent)

        hum_note = "Cao" if hum >= 80.0 else ""
        self.card_hum.set_data(f"{hum:.1f} %", hum_note, "#18181B")

        self.card_pres.set_data(f"{pres:.1f} hPa", "", "#18181B")

        self.card_cond.set_data(cond, f"Cảm nhận {feels:.1f}°C", "#18181B")

        if temp >= 33.0:
            self.lbl_advisory.setText("Nóng — nên bật quạt/điều hòa")
        elif hum >= 82.0:
            self.lbl_advisory.setText("Ẩm cao — nên bật quạt")
        else:
            self.lbl_advisory.setText("Ổn định")

        self.lbl_last_update.setText(self._latest["time_str"])

    # ------------------------------------------------------------------
    # Chart & CSV methods (Cột 3)
    # ------------------------------------------------------------------
    def _on_data_store_changed(self) -> None:
        if self.combo_chart.currentIndex() != 0:
            self.render_chart()

    def _on_chart_mode_changed(self) -> None:
        self.render_chart()

    def _on_load_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file dữ liệu CSV",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path:
            return
        try:
            self.data_store.load_csv(path)
            if self.combo_chart.currentIndex() == 0:
                self.combo_chart.setCurrentIndex(1)
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi đọc CSV", str(exc))

    def _on_regen_sample(self) -> None:
        self.data_store.regenerate_sample(240)
        if self.combo_chart.currentIndex() == 0:
            self.combo_chart.setCurrentIndex(1)

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu dữ liệu hiện tại ra CSV",
            "environment_data.csv",
            "CSV Files (*.csv)",
        )
        if not path:
            return
        try:
            self.data_store.save_csv(path)
            QMessageBox.information(self, "Xuất thành công", f"Đã lưu dữ liệu tại:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi xuất CSV", str(exc))

    def _update_chart_stats_strip(self, mode: int) -> None:
        if mode == 0:
            if not self._temps:
                self.lbl_chart_stats.setText("--")
                return
            temps = np.array(self._temps, dtype=float)
            hums = np.array(self._hums, dtype=float)
            self.lbl_chart_stats.setText(
                f"Nhiệt độ: {temps.mean():.1f}°C ({temps.min():.1f}–{temps.max():.1f})"
                f"   |   "
                f"Độ ẩm: {hums.mean():.1f}% ({hums.min():.1f}–{hums.max():.1f})"
            )
            return

        df = self.data_store.df
        num_cols = self.data_store.get_numeric_columns()
        parts = []
        for col in num_cols[:2]:
            vals = df[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            label = get_column_label(col)
            parts.append(
                f"{label}: {vals.mean():.1f} ({vals.min():.1f}–{vals.max():.1f})"
            )
        self.lbl_chart_stats.setText("   |   ".join(parts) if parts else "--")

    def render_chart(self) -> None:
        mode = self.combo_chart.currentIndex()
        if mode == 0:
            self.lbl_chart_source.setText(f"{len(self._temps)}/{MAX_POINTS} mẫu")
            self._render_realtime_chart()
        else:
            self.lbl_chart_source.setText(self.data_store.source_name)
            self._render_dataset_chart(mode)
        self._update_chart_stats_strip(mode)

    def _render_realtime_chart(self) -> None:
        fig = self.canvas.fig
        fig.clear()

        if not self._temps:
            self.canvas.draw_idle()
            return

        x = list(range(len(self._temps)))
        temps = list(self._temps)
        hums = list(self._hums)

        ax1, ax2 = fig.subplots(2, 1, sharex=True)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.11, hspace=0.30)

        ax1.plot(x, temps, color="#DC2626", linewidth=1.5, marker="o", markersize=2.0)
        ax1.fill_between(x, temps, min(temps) - 1.5, color="#DC2626", alpha=0.06)
        ax1.axhline(33.0, color="#B91C1C", linestyle="--", linewidth=1.0, alpha=0.65, label="33°C")
        ax1.set_ylim(min(temps) - 1.5, max(max(temps), 33.0) + 2.4)
        ax1.set_title("Nhiệt độ (°C)", fontsize=9.5, fontweight="bold", color="#18181B", loc="left")
        ax1.set_ylabel("°C", fontsize=8.5, color="#52525B")
        ax1.grid(True, linestyle="--", alpha=0.35, color="#D4D4D8")
        ax1.legend(loc="upper left", fontsize=7.5, frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_color("#D4D4D8")
        ax1.spines["bottom"].set_color("#D4D4D8")

        ax2.plot(x, hums, color="#2563EB", linewidth=1.5, marker="o", markersize=2.0)
        ax2.fill_between(x, hums, min(hums) - 4.0, color="#2563EB", alpha=0.06)
        ax2.set_ylim(min(hums) - 4.0, max(hums) + 4.5)
        ax2.set_title("Độ ẩm (%)", fontsize=9.5, fontweight="bold", color="#18181B", loc="left")
        ax2.set_ylabel("%", fontsize=8.5, color="#52525B")
        ax2.grid(True, linestyle="--", alpha=0.35, color="#D4D4D8")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_color("#D4D4D8")
        ax2.spines["bottom"].set_color("#D4D4D8")

        labels = list(self._labels)
        step = max(1, len(labels) // 5)
        tick_pos = list(range(0, len(labels), step))
        ax2.set_xticks(tick_pos)
        ax2.set_xticklabels([labels[i] for i in tick_pos], fontsize=7.8, color="#52525B")

        ax1.tick_params(axis="y", labelsize=8, colors="#52525B")
        ax2.tick_params(axis="y", labelsize=8, colors="#52525B")

        self.canvas.draw_idle()

    def _render_dataset_chart(self, mode: int) -> None:
        df = self.data_store.df
        num_cols = self.data_store.get_numeric_columns()
        fig = self.canvas.fig
        fig.clear()

        if not num_cols:
            self.canvas.draw_idle()
            return

        palette = ["#EF4444", "#0284C7", "#6366F1", "#10B981"]

        if mode == 1:
            # Dual-line chart from dataset / CSV
            c1 = num_cols[0]
            ax1 = fig.add_subplot(111)
            right_margin = 0.88 if len(num_cols) > 1 else 0.96
            fig.subplots_adjust(left=0.11, right=right_margin, top=0.89, bottom=0.13)
            x = np.arange(len(df))
            l1 = ax1.plot(x, df[c1].values, color="#EF4444", linewidth=1.8, label=get_column_label(c1))
            ax1.set_ylabel(get_column_label(c1), color="#DC2626", fontsize=9, fontweight="bold")
            ax1.tick_params(axis="y", labelcolor="#DC2626", labelsize=8)
            ax1.set_xlabel("Chỉ số mẫu (Giờ / Bản ghi)", fontsize=8.5, color="#475569")
            ax1.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
            lines = l1

            if len(num_cols) > 1:
                c2 = num_cols[1]
                ax2 = ax1.twinx()
                l2 = ax2.plot(
                    x,
                    df[c2].values,
                    color="#0284C7",
                    linewidth=1.6,
                    alpha=0.9,
                    label=get_column_label(c2),
                )
                ax2.set_ylabel(get_column_label(c2), color="#0284C7", fontsize=9, fontweight="bold")
                ax2.tick_params(axis="y", labelcolor="#0284C7", labelsize=8)
                ax2.spines["top"].set_visible(False)
                lines = l1 + l2
                ax1.set_title(
                    f"Diễn biến {get_column_label(c1)} & {get_column_label(c2)}",
                    fontsize=10.2,
                    fontweight="bold",
                    color="#0F172A",
                    pad=10,
                )
            else:
                ax1.set_title(
                    f"Diễn biến {get_column_label(c1)}",
                    fontsize=10.2,
                    fontweight="bold",
                    color="#0F172A",
                    pad=10,
                )

            labels = [ln.get_label() for ln in lines]
            ax1.legend(lines, labels, loc="upper left", fontsize=8, frameon=True, facecolor="#FFFFFF")
            ax1.spines["top"].set_visible(False)

        elif mode == 2:
            # Scatter & linear trendline
            ax = fig.add_subplot(111)
            fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.14)
            if len(num_cols) >= 2:
                cx, cy = num_cols[0], num_cols[1]
                pair = df[[cx, cy]].dropna()
                xv = pair[cx].values.astype(float)
                yv = pair[cy].values.astype(float)
                ax.scatter(xv, yv, color="#0284C7", alpha=0.65, s=24, edgecolors="#FFFFFF", linewidths=0.4)
                if len(xv) > 1 and np.std(xv) > 1e-9:
                    coef = np.polyfit(xv, yv, 1)
                    xs = np.linspace(xv.min(), xv.max(), 100)
                    ax.plot(
                        xs,
                        np.polyval(coef, xs),
                        color="#EF4444",
                        linewidth=2.0,
                        linestyle="--",
                        label="Đường xu hướng",
                    )
                    corr = np.corrcoef(xv, yv)[0, 1]
                    ax.set_title(
                        f"Tương quan {get_column_label(cx)} vs {get_column_label(cy)} (r = {corr:.3f})",
                        fontsize=9.8,
                        fontweight="bold",
                        color="#0F172A",
                        pad=10,
                    )
                    ax.legend(fontsize=8)
                ax.set_xlabel(get_column_label(cx), fontsize=9, color="#334155")
                ax.set_ylabel(get_column_label(cy), fontsize=9, color="#334155")
            else:
                cx = num_cols[0]
                ax.plot(df[cx].values, "o-", markersize=3, color="#0284C7")
                ax.set_title("Cần ≥ 2 cột số để vẽ biểu đồ tương quan", fontsize=10, color="#64748B")
            ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        else:
            # Histogram distribution (up to 3 stacked rows for clean vertical column fit)
            cols_to_plot = num_cols[:3]
            axes = fig.subplots(len(cols_to_plot), 1)
            if len(cols_to_plot) == 1:
                axes = [axes]
            fig.subplots_adjust(left=0.11, right=0.96, top=0.92, bottom=0.09, hspace=0.48)
            for idx, (ax, col) in enumerate(zip(axes, cols_to_plot)):
                vals = df[col].dropna().values
                color = palette[idx % len(palette)]
                ax.hist(vals, bins=18, color=color, alpha=0.72, edgecolor="#FFFFFF", linewidth=0.8)
                ax.axvline(
                    np.mean(vals),
                    color="#0F172A",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"TB: {np.mean(vals):.1f}",
                )
                ax.set_title(get_column_label(col), fontsize=9.5, fontweight="bold", color="#0F172A", loc="left")
                ax.set_ylabel("Tần suất", fontsize=8, color="#475569")
                ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
                ax.legend(fontsize=7.8, loc="upper right")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(labelsize=7.8)

        self.canvas.draw_idle()
