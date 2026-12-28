from typing import Dict, List

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from data_manager import EnvironmentDataStore
from pages.dashboard_page import DashboardPage
from pages.ml_page import MLForecastPage


class MainWindow(QMainWindow):
    """Cửa sổ chính: Top Header Bar + Dashboard 3 cột + Tab Dự báo AI (ML & LSTM)."""

    NAV_ITEMS = [
        "Điều khiển",
        "Dự báo",
    ]

    def __init__(self, parent=None, auto_start_monitor: bool = True):
        super().__init__(parent)
        self.setWindowTitle("IoT Control")
        self.setMinimumSize(980, 600)
        self.resize(1220, 720)

        self.data_store = EnvironmentDataStore(self)
        self.nav_buttons: List[QPushButton] = []
        self._shortcuts: List[QShortcut] = []

        self._build_ui(auto_start_monitor=auto_start_monitor)
        self._setup_shortcuts()
        self._apply_theme()

        self.dashboard_page.active_count_changed.connect(self._update_header_status)
        self._update_header_status()

        self.switch_page(0)

    def _build_ui(self, auto_start_monitor: bool = True) -> None:
        central = QWidget(self)
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Header Bar
        header = QFrame(central)
        header.setObjectName("TopHeader")
        header.setFixedHeight(44)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(14, 0, 14, 0)
        h_layout.setSpacing(12)

        lbl_brand = QLabel("IoT Control", header)
        lbl_brand.setObjectName("BrandTitle")
        h_layout.addWidget(lbl_brand)

        h_layout.addSpacing(8)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for idx, text in enumerate(self.NAV_ITEMS):
            btn = QPushButton(text, header)
            btn.setObjectName("TopNavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(30)
            btn.clicked.connect(lambda _checked, i=idx: self.switch_page(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            h_layout.addWidget(btn)

        h_layout.addStretch(1)

        self.lbl_header_devices = QLabel("Bật: 0 / 3", header)
        self.lbl_header_devices.setObjectName("HeaderBadge")
        self.lbl_header_devices.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h_layout.addWidget(self.lbl_header_devices)

        root.addWidget(header)

        # Stacked Pages
        self.stacked_widget = QStackedWidget(central)
        self.stacked_widget.setObjectName("PageStack")

        self.dashboard_page = DashboardPage(
            self.data_store,
            self.stacked_widget,
            auto_start=auto_start_monitor,
        )
        self.ml_page = MLForecastPage(self.data_store, self.stacked_widget)

        self.stacked_widget.addWidget(self.dashboard_page)  # index 0
        self.stacked_widget.addWidget(self.ml_page)         # index 1

        root.addWidget(self.stacked_widget, 1)

    def _setup_shortcuts(self) -> None:
        for device_id, card in self.dashboard_page.device_cards.items():
            shortcut = QShortcut(QKeySequence(str(device_id)), self)
            shortcut.activated.connect(card.toggle_state)
            self._shortcuts.append(shortcut)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QWidget#CentralRoot, QStackedWidget#PageStack {
                background-color: #F4F4F5;
            }
            QFrame#TopHeader {
                background-color: #FFFFFF;
                border-bottom: 1px solid #D4D4D8;
            }
            QLabel#BrandTitle {
                color: #18181B;
                font-size: 14px;
                font-weight: 700;
            }
            QLabel#HeaderBadge {
                color: #52525B;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton#TopNavButton {
                background-color: transparent;
                color: #52525B;
                border: 1px solid transparent;
                border-radius: 4px;
                padding: 4px 12px;
                font-size: 12.5px;
                font-weight: 500;
            }
            QPushButton#TopNavButton:hover {
                background-color: #F4F4F5;
                color: #18181B;
            }
            QPushButton#TopNavButton:checked {
                background-color: #EFF6FF;
                color: #1D4ED8;
                border: 1px solid #BFDBFE;
                font-weight: 600;
            }
            """
        )

    def switch_page(self, index: int) -> None:
        index = max(0, min(index, self.stacked_widget.count() - 1))
        self.stacked_widget.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)
        # Chỉ bật phím tắt 1–3 khi đang ở trang Điều khiển
        on_dashboard = index == 0
        for shortcut in self._shortcuts:
            shortcut.setEnabled(on_dashboard)

    def _update_header_status(self) -> None:
        count = self.dashboard_page.active_count()
        total = len(self.dashboard_page.device_cards)
        self.lbl_header_devices.setText(f"Bật: {count} / {total}")

    # ---- Backward-compatible proxy attributes & methods for DashboardPage ----
    @property
    def device_cards(self):
        return self.dashboard_page.device_cards

    @property
    def lbl_summary(self):
        return self.dashboard_page.lbl_summary

    @property
    def btn_all_on(self):
        return self.dashboard_page.btn_all_on

    @property
    def btn_all_off(self):
        return self.dashboard_page.btn_all_off

    @property
    def log_view(self):
        return self.dashboard_page.log_view

    @property
    def btn_clear_log(self):
        return self.dashboard_page.btn_clear_log

    def active_count(self) -> int:
        return self.dashboard_page.active_count()

    def get_device_states(self) -> Dict[int, bool]:
        return self.dashboard_page.get_device_states()

    def set_all_devices(self, state: bool) -> None:
        self.dashboard_page.set_all_devices(state)

    def clear_log(self) -> None:
        self.dashboard_page.clear_log()

    def closeEvent(self, event) -> None:
        self.dashboard_page.stop_stream()
        self.ml_page.stop_training(wait=True)
        super().closeEvent(event)
