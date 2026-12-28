import math

import matplotlib

matplotlib.use("Qt5Agg")
matplotlib.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    pyqtProperty,
    pyqtSignal,
)
from PyQt5.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class ToggleSwitch(QAbstractButton):
    """Công tắc gạt mượt mà hỗ trợ animation bằng QPropertyAnimation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(42, 22)
        self.setCursor(Qt.PointingHandCursor)

        self._offset = 0.0
        self._hovered = False

        self._animation = QPropertyAnimation(self, b"offset", self)
        self._animation.setDuration(160)
        self._animation.setEasingCurve(QEasingCurve.InOutCubic)

        self.toggled.connect(self._start_animation)

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, value: float) -> None:
        self._offset = max(0.0, min(1.0, float(value)))
        self.update()

    offset = pyqtProperty(float, fget=_get_offset, fset=_set_offset)

    def _start_animation(self, checked: bool) -> None:
        self._animation.stop()
        self._animation.setStartValue(self._offset)
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def setChecked(self, checked: bool) -> None:
        super().setChecked(checked)
        self._animation.stop()
        self._offset = 1.0 if checked else 0.0
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        radius = rect.height() / 2.0

        if not self.isEnabled():
            track_color = QColor("#E4E4E7")
            thumb_border = QColor("#D4D4D8")
        elif self._offset >= 0.5:
            track_color = QColor("#15803D") if self._hovered else QColor("#16A34A")
            thumb_border = QColor("#15803D")
        else:
            off_color = QColor("#A1A1AA") if self._hovered else QColor("#D4D4D8")
            on_color = QColor("#15803D") if self._hovered else QColor("#16A34A")
            t = self._offset
            track_color = QColor(
                int(off_color.red() + (on_color.red() - off_color.red()) * t),
                int(off_color.green() + (on_color.green() - off_color.green()) * t),
                int(off_color.blue() + (on_color.blue() - off_color.blue()) * t),
            )
            thumb_border = QColor("#A1A1AA")

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(track_color))
        painter.drawRoundedRect(rect, radius, radius)

        margin = 2.5
        thumb_diameter = self.height() - 2.0 * margin
        travel = self.width() - 2.0 * margin - thumb_diameter
        thumb_x = margin + self._offset * travel
        thumb_rect = QRectF(thumb_x, margin, thumb_diameter, thumb_diameter)

        painter.setPen(QPen(thumb_border, 1.0))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(thumb_rect)


class DeviceIcon(QWidget):
    """Biểu tượng vector vẽ bằng QPainter cho từng loại thiết bị."""

    def __init__(self, icon_type: str = "light", parent=None, size: int = 44):
        super().__init__(parent)
        self._icon_type = icon_type
        self._active = False
        self.setFixedSize(size, size)

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.scale(self.width() / 44.0, self.height() / 44.0)

        bg_color = QColor("#D1FAE5") if self._active else QColor("#F1F5F9")
        fg_color = QColor("#059669") if self._active else QColor("#64748B")

        painter.setPen(Qt.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(QRectF(0, 0, 44, 44), 12, 12)

        pen = QPen(fg_color, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        if self._icon_type == "light":
            bulb_rect = QRectF(14, 9, 16, 16)
            if self._active:
                painter.setBrush(QColor(16, 185, 129, 50))
            painter.drawEllipse(bulb_rect)
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(QPointF(18, 25), QPointF(26, 25))
            painter.drawLine(QPointF(18.5, 29), QPointF(25.5, 29))
            painter.drawLine(QPointF(20, 33), QPointF(24, 33))
            if self._active:
                painter.drawLine(QPointF(22, 4), QPointF(22, 6.5))
                painter.drawLine(QPointF(9, 17), QPointF(11.5, 17))
                painter.drawLine(QPointF(32.5, 17), QPointF(35, 17))
                painter.drawLine(QPointF(12.5, 7.5), QPointF(14.5, 9.5))
                painter.drawLine(QPointF(29.5, 9.5), QPointF(31.5, 7.5))
        elif self._icon_type == "fan":
            cx, cy = 22.0, 22.0
            for angle_deg in (0, 120, 240):
                angle = math.radians(angle_deg - 90)
                bx = cx + math.cos(angle) * 6.5
                by = cy + math.sin(angle) * 6.5
                path = QPainterPath()
                path.addEllipse(QRectF(bx - 4.2, by - 4.2, 8.4, 8.4))
                if self._active:
                    painter.setBrush(QColor(16, 185, 129, 55))
                painter.drawPath(path)
            painter.setBrush(fg_color)
            painter.drawEllipse(QRectF(cx - 2.6, cy - 2.6, 5.2, 5.2))
        elif self._icon_type == "ac":
            unit_rect = QRectF(9, 11, 26, 13)
            if self._active:
                painter.setBrush(QColor(16, 185, 129, 45))
            painter.drawRoundedRect(unit_rect, 3, 3)
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(QPointF(13, 19.5), QPointF(31, 19.5))
            painter.setBrush(fg_color)
            painter.drawEllipse(QRectF(28.5, 14, 2.5, 2.5))
            painter.setBrush(Qt.NoBrush)
            for x in (15, 22, 29):
                path = QPainterPath()
                path.moveTo(x, 27)
                path.cubicTo(x - 2, 30, x + 2, 32, x, 35)
                painter.drawPath(path)
        else:
            plug_body = QRectF(15, 17, 14, 11)
            if self._active:
                painter.setBrush(QColor(16, 185, 129, 50))
            painter.drawRoundedRect(plug_body, 3, 3)
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(QPointF(18.5, 10), QPointF(18.5, 17))
            painter.drawLine(QPointF(25.5, 10), QPointF(25.5, 17))
            painter.drawLine(QPointF(22, 28), QPointF(22, 35))


class DeviceCard(QFrame):
    """Thẻ điều khiển độc lập cho một thiết bị (ON / OFF)."""

    state_changed = pyqtSignal(int, bool)

    def __init__(
        self,
        device_id: int,
        name: str,
        subtitle: str,
        icon_type: str = "plug",
        parent=None,
        compact: bool = False,
    ):
        super().__init__(parent)
        self._device_id = device_id
        self._device_name = name
        self._subtitle = subtitle
        self._is_on = False
        self._compact = compact

        self.setObjectName("DeviceCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMinimumHeight(76 if compact else 148)

        self._build_ui(icon_type)
        self._apply_visual_state()

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def device_subtitle(self) -> str:
        return self._subtitle

    @property
    def is_on(self) -> bool:
        return self._is_on

    def _build_ui(self, icon_type: str) -> None:
        root = QVBoxLayout(self)
        if self._compact:
            root.setContentsMargins(10, 8, 10, 8)
            root.setSpacing(6)
        else:
            root.setContentsMargins(14, 12, 14, 12)
            root.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        icon_size = 36 if self._compact else 40
        self.icon_widget = DeviceIcon(icon_type, self, size=icon_size)
        self.status_dot = QLabel(self)
        self.status_dot.setFixedSize(8, 8)

        self.lbl_name = QLabel(self._device_name, self)
        self.lbl_name.setObjectName("DeviceName")

        self.lbl_subtitle = QLabel(self._subtitle, self)
        self.lbl_subtitle.setObjectName("DeviceSubtitle")

        self.status_pill = QFrame(self)
        self.status_pill.setObjectName("StatusPill")
        pill_layout = QHBoxLayout(self.status_pill)
        pill_layout.setContentsMargins(8, 0, 8, 0)
        pill_layout.setSpacing(6)
        self.lbl_status = QLabel(self.status_pill)
        self.lbl_status.setObjectName("StatusText")
        pill_layout.addWidget(self.lbl_status)

        self.lbl_shortcut = QLabel(f"Phím [{self._device_id}]", self)
        self.lbl_shortcut.setObjectName("ShortcutHint")

        self.toggle_switch = ToggleSwitch(self)
        self.toggle_switch.setToolTip(f"{self._device_name} (Phím {self._device_id})")
        self.toggle_switch.toggled.connect(self._on_toggle_clicked)

        if self._compact:
            top_row.addWidget(self.status_dot, 0, Qt.AlignVCenter)
            top_row.addWidget(self.lbl_name, 1, Qt.AlignVCenter)
            top_row.addWidget(self.toggle_switch, 0, Qt.AlignVCenter)
            root.addLayout(top_row)

            self.icon_widget.hide()
            self.lbl_subtitle.hide()
            self.status_pill.hide()
            self.lbl_shortcut.hide()
            self.setToolTip(f"Phím {self._device_id}")
        else:
            top_row.addWidget(self.icon_widget)
            title_col = QVBoxLayout()
            title_col.setSpacing(2)
            title_col.addWidget(self.lbl_name)
            title_col.addWidget(self.lbl_subtitle)
            self.lbl_subtitle.setVisible(bool(self._subtitle))
            top_row.addLayout(title_col, 1)
            top_row.addWidget(self.toggle_switch, 0, Qt.AlignVCenter)
            root.addLayout(top_row)

            mid_row = QHBoxLayout()
            mid_row.setSpacing(8)
            pill_layout.insertWidget(0, self.status_dot)
            self.status_pill.setFixedHeight(24)
            mid_row.addWidget(self.status_pill, 0, Qt.AlignLeft)
            mid_row.addStretch(1)
            mid_row.addWidget(self.lbl_shortcut)
            root.addLayout(mid_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6 if self._compact else 8)

        btn_height = 26 if self._compact else 32
        self.btn_on = QPushButton("Bật", self)
        self.btn_on.setObjectName("BtnOn")
        self.btn_on.setCursor(Qt.PointingHandCursor)
        self.btn_on.setMinimumHeight(btn_height)
        self.btn_on.clicked.connect(lambda: self.set_state(True))

        self.btn_off = QPushButton("Tắt", self)
        self.btn_off.setObjectName("BtnOff")
        self.btn_off.setCursor(Qt.PointingHandCursor)
        self.btn_off.setMinimumHeight(btn_height)
        self.btn_off.clicked.connect(lambda: self.set_state(False))

        btn_row.addWidget(self.btn_on)
        btn_row.addWidget(self.btn_off)
        root.addLayout(btn_row)

    def _on_toggle_clicked(self, checked: bool) -> None:
        self.set_state(checked, emit_signal=True)

    def toggle_state(self) -> None:
        self.set_state(not self._is_on, emit_signal=True)

    def set_state(self, is_on: bool, emit_signal: bool = True) -> None:
        is_on = bool(is_on)
        if is_on == self._is_on:
            return

        self._is_on = is_on

        self.toggle_switch.blockSignals(True)
        self.toggle_switch.setChecked(self._is_on)
        self.toggle_switch.blockSignals(False)

        self._apply_visual_state()

        if emit_signal:
            self.state_changed.emit(self._device_id, self._is_on)

    def _apply_visual_state(self) -> None:
        self.icon_widget.set_active(self._is_on)
        name_font = "13px" if self._compact else "14px"
        sub_font = "11px" if self._compact else "11.5px"
        btn_pad = "3px 8px" if self._compact else "5px 10px"

        if self._is_on:
            self.setStyleSheet(
                f"""
                QFrame#DeviceCard {{
                    background-color: #F7FDF9;
                    border: 1px solid #86EFAC;
                    border-radius: 4px;
                }}
                QLabel#DeviceName {{
                    color: #18181B;
                    font-size: {name_font};
                    font-weight: 600;
                }}
                QLabel#DeviceSubtitle {{
                    color: #52525B;
                    font-size: {sub_font};
                }}
                QFrame#StatusPill {{
                    background-color: #DCFCE7;
                    border: 1px solid #86EFAC;
                    border-radius: 4px;
                }}
                QLabel#StatusText {{
                    color: #166534;
                    font-size: 11px;
                    font-weight: 600;
                }}
                QLabel#ShortcutHint {{
                    color: #71717A;
                    font-size: 11px;
                }}
                QPushButton#BtnOn {{
                    background-color: #DCFCE7;
                    color: #166534;
                    border: 1px solid #86EFAC;
                    border-radius: 4px;
                    font-size: 12px;
                    font-weight: 600;
                    padding: {btn_pad};
                }}
                QPushButton#BtnOn:disabled {{
                    background-color: #DCFCE7;
                    color: #166534;
                    border: 1px solid #86EFAC;
                }}
                QPushButton#BtnOff {{
                    background-color: #FFFFFF;
                    color: #3F3F46;
                    border: 1px solid #D4D4D8;
                    border-radius: 4px;
                    font-size: 12px;
                    font-weight: 500;
                    padding: {btn_pad};
                }}
                QPushButton#BtnOff:hover {{
                    background-color: #F4F4F5;
                    border-color: #A1A1AA;
                }}
                QPushButton#BtnOff:pressed {{
                    background-color: #E4E4E7;
                }}
                """
            )
            self.status_dot.setStyleSheet(
                "background-color: #16A34A; border-radius: 4px;"
            )
            self.lbl_status.setText("Bật")
            self.btn_on.setEnabled(False)
            self.btn_off.setEnabled(True)
        else:
            self.setStyleSheet(
                f"""
                QFrame#DeviceCard {{
                    background-color: #FFFFFF;
                    border: 1px solid #E4E4E7;
                    border-radius: 4px;
                }}
                QLabel#DeviceName {{
                    color: #18181B;
                    font-size: {name_font};
                    font-weight: 600;
                }}
                QLabel#DeviceSubtitle {{
                    color: #71717A;
                    font-size: {sub_font};
                }}
                QFrame#StatusPill {{
                    background-color: #F4F4F5;
                    border: 1px solid #E4E4E7;
                    border-radius: 4px;
                }}
                QLabel#StatusText {{
                    color: #52525B;
                    font-size: 11px;
                    font-weight: 500;
                }}
                QLabel#ShortcutHint {{
                    color: #71717A;
                    font-size: 11px;
                }}
                QPushButton#BtnOn {{
                    background-color: #FFFFFF;
                    color: #18181B;
                    border: 1px solid #D4D4D8;
                    border-radius: 4px;
                    font-size: 12px;
                    font-weight: 500;
                    padding: {btn_pad};
                }}
                QPushButton#BtnOn:hover {{
                    background-color: #F0FDF4;
                    color: #166534;
                    border: 1px solid #86EFAC;
                }}
                QPushButton#BtnOn:pressed {{
                    background-color: #DCFCE7;
                }}
                QPushButton#BtnOff {{
                    background-color: #F4F4F5;
                    color: #71717A;
                    border: 1px solid #E4E4E7;
                    border-radius: 4px;
                    font-size: 12px;
                    font-weight: 500;
                    padding: {btn_pad};
                }}
                QPushButton#BtnOff:disabled {{
                    background-color: #F4F4F5;
                    color: #71717A;
                    border: 1px solid #E4E4E7;
                }}
                """
            )
            self.status_dot.setStyleSheet(
                "background-color: #D4D4D8; border-radius: 4px;"
            )
            self.lbl_status.setText("Tắt")
            self.btn_on.setEnabled(True)
            self.btn_off.setEnabled(False)


class MetricCard(QFrame):
    """Ô hiển thị một thông số môi trường / thời tiết."""

    def __init__(
        self,
        title: str,
        value: str,
        subtitle: str = "",
        accent_color: str = "#18181B",
        parent=None,
        compact: bool = False,
    ):
        super().__init__(parent)
        self._accent_color = accent_color
        self._compact = compact
        self.setObjectName("MetricCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(44 if compact else 72)

        root = QVBoxLayout(self)
        if compact:
            root.setContentsMargins(10, 7, 10, 7)
            root.setSpacing(2)
            row = QHBoxLayout()
            row.setSpacing(8)
            self.lbl_title = QLabel(title, self)
            self.lbl_title.setObjectName("MetricTitle")
            self.lbl_value = QLabel(value, self)
            self.lbl_value.setObjectName("MetricValue")
            self.lbl_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(self.lbl_title)
            row.addStretch(1)
            row.addWidget(self.lbl_value)
            root.addLayout(row)

            self.lbl_subtitle = QLabel(subtitle, self)
            self.lbl_subtitle.setObjectName("MetricSubtitle")
            self.lbl_subtitle.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.lbl_subtitle.setVisible(bool(subtitle))
            root.addWidget(self.lbl_subtitle)
        else:
            root.setContentsMargins(12, 10, 12, 10)
            root.setSpacing(2)
            self.lbl_title = QLabel(title, self)
            self.lbl_title.setObjectName("MetricTitle")
            root.addWidget(self.lbl_title)

            self.lbl_value = QLabel(value, self)
            self.lbl_value.setObjectName("MetricValue")
            root.addWidget(self.lbl_value)

            self.lbl_subtitle = QLabel(subtitle, self)
            self.lbl_subtitle.setObjectName("MetricSubtitle")
            self.lbl_subtitle.setVisible(bool(subtitle))
            root.addWidget(self.lbl_subtitle)

        self._apply_style()

    def set_data(self, value: str, subtitle: str = "", accent_color: str = None) -> None:
        self.lbl_value.setText(value)
        self.lbl_subtitle.setText(subtitle)
        self.lbl_subtitle.setVisible(bool(subtitle))
        if accent_color is not None and accent_color != self._accent_color:
            self._accent_color = accent_color
            self._apply_style()

    def _apply_style(self) -> None:
        title_font = "12px" if self._compact else "12px"
        val_font = "15px" if self._compact else "18px"
        val_color = "#B91C1C" if self._accent_color in ("#DC2626", "#EF4444", "#B91C1C") else "#18181B"
        self.setStyleSheet(
            f"""
            QFrame#MetricCard {{
                background-color: #FAFAFA;
                border: 1px solid #E4E4E7;
                border-radius: 4px;
            }}
            QLabel#MetricTitle {{
                color: #52525B;
                font-size: {title_font};
                font-weight: 500;
            }}
            QLabel#MetricValue {{
                color: {val_color};
                font-size: {val_font};
                font-weight: 700;
            }}
            QLabel#MetricSubtitle {{
                color: #71717A;
                font-size: 10.5px;
            }}
            """
        )


class MplCanvas(FigureCanvasQTAgg):
    """Canvas Matplotlib nhúng trực tiếp vào giao diện PyQt5."""

    def __init__(self, width: float = 7.0, height: float = 4.2, dpi: int = 100, parent=None):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor="#FFFFFF")
        super().__init__(self.fig)
        if parent is not None:
            self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()
