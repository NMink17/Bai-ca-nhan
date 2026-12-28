from typing import Dict, List, Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from data_manager import EnvironmentDataStore, get_column_label
from ml_engine import ModelResult, train_and_evaluate
from widgets import MplCanvas


class TrainWorker(QThread):
    """Luồng nền huấn luyện mô hình ML và PyTorch LSTM để không đơ giao diện."""

    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        series: np.ndarray,
        models: List[str],
        lookback: int,
        forecast_steps: int,
        epochs: int,
        hidden_size: int,
        parent=None,
    ):
        super().__init__(parent)
        self.series = series
        self.models = models
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.epochs = epochs
        self.hidden_size = hidden_size
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            results = train_and_evaluate(
                series=self.series,
                models=self.models,
                lookback=self.lookback,
                forecast_steps=self.forecast_steps,
                epochs=self.epochs,
                hidden_size=self.hidden_size,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_check=lambda: self._cancel,
            )
            if not self._cancel:
                self.finished_ok.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class MLForecastPage(QWidget):
    """Chức năng 3: Dự báo chuỗi thời gian bằng Machine Learning (scikit-learn) & LSTM (PyTorch)."""

    def __init__(self, data_store: EnvironmentDataStore, parent=None):
        super().__init__(parent)
        self.data_store = data_store
        self.worker: Optional[TrainWorker] = None
        self.last_results: Dict[str, ModelResult] = {}
        self.last_target_label: str = ""

        self.data_store.data_changed.connect(self._sync_target_columns)

        self._build_ui()
        self._apply_theme()
        self._sync_target_columns()
        self._draw_placeholder()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Control Panel
        header = QFrame(self)
        header.setObjectName("PageHeader")
        h_outer = QVBoxLayout(header)
        h_outer.setContentsMargins(12, 10, 12, 10)
        h_outer.setSpacing(8)

        # Row 1: target + model selector + action buttons
        ctrl1 = QHBoxLayout()
        ctrl1.setSpacing(8)

        ctrl1.addWidget(self._make_label("Cột:", header))
        self.combo_target = QComboBox(header)
        self.combo_target.setMinimumWidth(145)
        self.combo_target.setMinimumHeight(30)
        ctrl1.addWidget(self.combo_target)

        ctrl1.addSpacing(6)
        ctrl1.addWidget(self._make_label("Mô hình:", header))
        self.combo_model = QComboBox(header)
        self.combo_model.addItem("Tất cả", "all")
        self.combo_model.addItem("LSTM", "lstm")
        self.combo_model.addItem("Random Forest", "random_forest")
        self.combo_model.addItem("Ridge", "ridge")
        self.combo_model.setMinimumWidth(145)
        self.combo_model.setMinimumHeight(30)
        ctrl1.addWidget(self.combo_model)

        ctrl1.addStretch(1)

        self.btn_train = QPushButton("Chạy", header)
        self.btn_train.setObjectName("BtnTrain")
        self.btn_train.setCursor(Qt.PointingHandCursor)
        self.btn_train.setMinimumHeight(30)
        self.btn_train.clicked.connect(self.start_training)
        ctrl1.addWidget(self.btn_train)

        self.btn_stop = QPushButton("Dừng", header)
        self.btn_stop.setObjectName("BtnStop")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setMinimumHeight(30)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(lambda: self.stop_training(wait=False))
        ctrl1.addWidget(self.btn_stop)

        h_outer.addLayout(ctrl1)

        # Row 2: hyperparameters + progress + status
        ctrl2 = QHBoxLayout()
        ctrl2.setSpacing(8)

        ctrl2.addWidget(self._make_label("Lookback:", header))
        self.spin_lookback = QSpinBox(header)
        self.spin_lookback.setRange(4, 48)
        self.spin_lookback.setValue(12)
        self.spin_lookback.setMinimumHeight(26)
        ctrl2.addWidget(self.spin_lookback)

        ctrl2.addWidget(self._make_label("Bước:", header))
        self.spin_horizon = QSpinBox(header)
        self.spin_horizon.setRange(5, 72)
        self.spin_horizon.setValue(24)
        self.spin_horizon.setMinimumHeight(26)
        ctrl2.addWidget(self.spin_horizon)

        ctrl2.addWidget(self._make_label("Epochs:", header))
        self.spin_epochs = QSpinBox(header)
        self.spin_epochs.setRange(5, 200)
        self.spin_epochs.setValue(35)
        self.spin_epochs.setMinimumHeight(26)
        ctrl2.addWidget(self.spin_epochs)

        ctrl2.addWidget(self._make_label("Hidden:", header))
        self.spin_hidden = QSpinBox(header)
        self.spin_hidden.setRange(8, 128)
        self.spin_hidden.setSingleStep(8)
        self.spin_hidden.setValue(32)
        self.spin_hidden.setMinimumHeight(26)
        ctrl2.addWidget(self.spin_hidden)

        ctrl2.addSpacing(8)
        self.progress_bar = QProgressBar(header)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setMinimumWidth(140)
        ctrl2.addWidget(self.progress_bar, 1)

        self.lbl_status = QLabel("Sẵn sàng", header)
        self.lbl_status.setStyleSheet("color: #52525B; font-size: 11.5px;")
        self.lbl_status.setMinimumWidth(160)
        ctrl2.addWidget(self.lbl_status)

        h_outer.addLayout(ctrl2)
        layout.addWidget(header)

        # Chart Panel
        chart_card = QFrame(self)
        chart_card.setObjectName("ChartCard")
        c_layout = QVBoxLayout(chart_card)
        c_layout.setContentsMargins(8, 4, 8, 8)
        c_layout.setSpacing(2)

        self.canvas = MplCanvas(width=8.4, height=3.6, dpi=100, parent=chart_card)
        self.toolbar = NavigationToolbar2QT(self.canvas, chart_card)
        self.toolbar.setMaximumHeight(26)
        self.toolbar.setStyleSheet("background-color: #FFFFFF; border: none;")
        c_layout.addWidget(self.toolbar)
        c_layout.addWidget(self.canvas, 1)

        layout.addWidget(chart_card, 1)

        # Metrics Table
        metrics_card = QFrame(self)
        metrics_card.setObjectName("MetricsCard")
        m_layout = QVBoxLayout(metrics_card)
        m_layout.setContentsMargins(12, 8, 12, 10)
        m_layout.setSpacing(6)

        lbl_metrics = QLabel("Kết quả", metrics_card)
        lbl_metrics.setObjectName("SectionTitle")
        m_layout.addWidget(lbl_metrics)

        self.metrics_table = QTableWidget(0, 5, metrics_card)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Mô hình", "MAE", "RMSE", "R²", "Giây"]
        )
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.verticalHeader().setDefaultSectionSize(28)
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.metrics_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.metrics_table.setMaximumHeight(140)
        self.metrics_table.setMinimumHeight(118)
        m_layout.addWidget(self.metrics_table)

        layout.addWidget(metrics_card)

    @staticmethod
    def _make_label(text: str, parent) -> QLabel:
        lbl = QLabel(text, parent)
        lbl.setStyleSheet("color: #3F3F46; font-size: 12px; font-weight: 500;")
        return lbl

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QFrame#PageHeader, QFrame#ChartCard, QFrame#MetricsCard {
                background-color: #FFFFFF;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
            }
            QLabel#SectionTitle {
                color: #18181B;
                font-size: 12.5px;
                font-weight: 700;
            }
            QComboBox, QSpinBox {
                background-color: #FFFFFF;
                color: #18181B;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 12px;
            }
            QPushButton#BtnTrain {
                background-color: #2563EB;
                color: #FFFFFF;
                border: 1px solid #1D4ED8;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 600;
                padding: 4px 18px;
            }
            QPushButton#BtnTrain:hover {
                background-color: #1D4ED8;
            }
            QPushButton#BtnTrain:disabled {
                background-color: #93C5FD;
                border-color: #93C5FD;
            }
            QPushButton#BtnStop {
                background-color: #F4F4F5;
                color: #18181B;
                border: 1px solid #D4D4D8;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 500;
                padding: 4px 14px;
            }
            QPushButton#BtnStop:hover:enabled {
                background-color: #E4E4E7;
            }
            QPushButton#BtnStop:disabled {
                color: #A1A1AA;
                border-color: #E4E4E7;
            }
            QProgressBar {
                background-color: #F4F4F5;
                border: 1px solid #D4D4D8;
                border-radius: 3px;
                text-align: center;
                font-size: 10.5px;
                color: #18181B;
            }
            QProgressBar::chunk {
                background-color: #2563EB;
                border-radius: 2px;
            }
            QTableWidget {
                background-color: #FFFFFF;
                border: 1px solid #E4E4E7;
                border-radius: 4px;
                gridline-color: #E4E4E7;
                font-size: 12px;
            }
            QHeaderView::section {
                background-color: #F4F4F5;
                color: #3F3F46;
                font-weight: 600;
                padding: 5px;
                border: none;
                border-bottom: 1px solid #D4D4D8;
            }
            """
        )

    def _sync_target_columns(self) -> None:
        current = self.combo_target.currentData()
        self.combo_target.clear()
        for col in self.data_store.get_numeric_columns():
            self.combo_target.addItem(get_column_label(col), col)
        if current is not None:
            idx = self.combo_target.findData(current)
            if idx >= 0:
                self.combo_target.setCurrentIndex(idx)

    def _draw_placeholder(self) -> None:
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "Nhấn Chạy để dự báo",
            ha="center",
            va="center",
            fontsize=11,
            color="#71717A",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.canvas.draw_idle()

    def _selected_models(self) -> List[str]:
        choice = self.combo_model.currentData()
        if choice == "all":
            return ["ridge", "random_forest", "lstm"]
        return [choice]

    def start_training(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        col = self.combo_target.currentData()
        if not col:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Không có cột dữ liệu số để huấn luyện.")
            return

        series = self.data_store.df[col].dropna().to_numpy(dtype=np.float64)
        self.last_target_label = get_column_label(col)

        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("Đang chạy...")

        self.worker = TrainWorker(
            series=series,
            models=self._selected_models(),
            lookback=self.spin_lookback.value(),
            forecast_steps=self.spin_horizon.value(),
            epochs=self.spin_epochs.value(),
            hidden_size=self.spin_hidden.value(),
            parent=self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def stop_training(self, wait: bool = False) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            if wait:
                self.worker.wait(5000)
            self.lbl_status.setText("Đã dừng")
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.lbl_status.setText(msg)

    def _on_failed(self, err: str) -> None:
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status.setText(f"Lỗi: {err}")
        QMessageBox.warning(self, "Lỗi huấn luyện", err)

    def _on_finished(self, results: Dict[str, ModelResult]) -> None:
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(100)
        self.last_results = results

        best = min(results.values(), key=lambda r: r.rmse)
        self.lbl_status.setText(
            f"Xong · Tốt nhất: {best.model_name} (RMSE {best.rmse:.3f})"
        )
        self._populate_metrics(results, best.model_key)
        self._render_results(results)

    def _populate_metrics(self, results: Dict[str, ModelResult], best_key: str) -> None:
        ordered = sorted(results.values(), key=lambda r: r.rmse)
        self.metrics_table.setRowCount(len(ordered))
        for row, res in enumerate(ordered):
            values = [
                res.model_name,
                f"{res.mae:.3f}",
                f"{res.rmse:.3f}",
                f"{res.r2:.3f}",
                f"{res.train_seconds:.2f}",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if col == 0 else Qt.AlignCenter)
                if res.model_key == best_key:
                    item.setBackground(QColor("#F0FDF4"))
                    item.setForeground(QColor("#166534"))
                self.metrics_table.setItem(row, col, item)

    def _render_results(self, results: Dict[str, ModelResult]) -> None:
        fig = self.canvas.fig
        fig.clear()
        if not results:
            self._draw_placeholder()
            return

        has_loss = "lstm" in results and len(results["lstm"].loss_history) > 0
        if has_loss:
            gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], wspace=0.24)
            ax_pred = fig.add_subplot(gs[0, 0])
            ax_loss = fig.add_subplot(gs[0, 1])
            fig.subplots_adjust(left=0.065, right=0.975, top=0.87, bottom=0.16)
        else:
            ax_pred = fig.add_subplot(111)
            ax_loss = None
            fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.16)

        first = next(iter(results.values()))
        n_test = len(first.y_test)
        n_future = len(first.future_forecast)
        x_test = np.arange(n_test)
        x_future = np.arange(n_test, n_test + n_future)

        ax_pred.plot(x_test, first.y_test, color="#18181B", linewidth=1.8, label="Thực tế")

        colors = {
            "ridge": "#D97706",
            "random_forest": "#2563EB",
            "lstm": "#16A34A",
        }
        for key, res in results.items():
            color = colors.get(key, "#2563EB")
            ax_pred.plot(
                x_test,
                res.y_pred,
                color=color,
                linewidth=1.5,
                linestyle="-",
                label=f"{res.model_name}",
            )
            ax_pred.plot(
                np.concatenate(([x_test[-1]], x_future)),
                np.concatenate(([res.y_pred[-1]], res.future_forecast)),
                color=color,
                linewidth=1.6,
                linestyle="--",
            )

        ax_pred.axvline(n_test - 0.5, color="#71717A", linestyle=":", linewidth=1.2)
        ax_pred.axvspan(n_test - 0.5, n_test + n_future - 1, color="#F4F4F5", alpha=0.8, label="Dự báo")
        ax_pred.set_title(
            f"Dự báo: {self.last_target_label}",
            fontsize=10,
            fontweight="bold",
            color="#18181B",
            loc="left",
        )
        ax_pred.set_xlabel("Bước thời gian", fontsize=8.5, color="#52525B")
        ax_pred.set_ylabel(self.last_target_label, fontsize=8.5, color="#52525B")
        ax_pred.grid(True, linestyle="--", alpha=0.35, color="#D4D4D8")
        ax_pred.legend(loc="best", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#E4E4E7")
        ax_pred.spines["top"].set_visible(False)
        ax_pred.spines["right"].set_visible(False)
        ax_pred.tick_params(labelsize=8)

        if ax_loss is not None:
            losses = results["lstm"].loss_history
            epochs = np.arange(1, len(losses) + 1)
            ax_loss.plot(epochs, losses, color="#16A34A", linewidth=1.6)
            ax_loss.fill_between(epochs, losses, color="#16A34A", alpha=0.08)
            ax_loss.set_title("Loss (LSTM)", fontsize=10, fontweight="bold", color="#18181B", loc="left")
            ax_loss.set_xlabel("Epoch", fontsize=8.5, color="#52525B")
            ax_loss.set_ylabel("MSE", fontsize=8.5, color="#52525B")
            ax_loss.grid(True, linestyle="--", alpha=0.35, color="#D4D4D8")
            ax_loss.spines["top"].set_visible(False)
            ax_loss.spines["right"].set_visible(False)
            ax_loss.tick_params(labelsize=8)

        self.canvas.draw_idle()
