from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import QObject, pyqtSignal

COLUMN_LABELS: Dict[str, str] = {
    "temperature": "Nhiệt độ (°C)",
    "humidity": "Độ ẩm (%)",
    "pressure": "Áp suất (hPa)",
}


def get_column_label(col: str) -> str:
    return COLUMN_LABELS.get(col, col)


def generate_synthetic_weather(n_points: int = 240, seed: int = 42) -> pd.DataFrame:
    """Sinh dữ liệu thời tiết mô phỏng theo giờ có chu kỳ ngày-đêm thực tế."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_points, dtype=float)

    start_time = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(
        hours=n_points - 1
    )
    timestamps = [start_time + timedelta(hours=int(i)) for i in range(n_points)]

    # Nhiệt độ: chu kỳ 24h + xu hướng thời tiết dài ngày + nhiễu
    diurnal_temp = 4.2 * np.sin(2.0 * np.pi * (t - 8.0) / 24.0)
    synoptic_temp = 1.8 * np.sin(2.0 * np.pi * t / 96.0)
    noise_temp = rng.normal(0.0, 0.55, size=n_points)
    temperature = np.clip(27.5 + diurnal_temp + synoptic_temp + noise_temp, 16.0, 40.0)

    # Độ ẩm tương quan nghịch với nhiệt độ
    noise_hum = rng.normal(0.0, 2.2, size=n_points)
    humidity = np.clip(72.0 - 2.6 * (temperature - 27.5) + noise_hum, 30.0, 98.0)

    # Áp suất biến đổi chậm theo hệ thống thời tiết
    pressure_wave = 5.5 * np.cos(2.0 * np.pi * t / 120.0) + 1.2 * np.sin(2.0 * np.pi * t / 24.0)
    noise_pres = rng.normal(0.0, 0.6, size=n_points)
    pressure = np.clip(1012.0 + pressure_wave + noise_pres, 995.0, 1028.0)

    return pd.DataFrame(
        {
            "timestamp": pd.Series(timestamps).dt.strftime("%Y-%m-%d %H:%M"),
            "temperature": np.round(temperature, 2),
            "humidity": np.round(humidity, 2),
            "pressure": np.round(pressure, 2),
        }
    )


class EnvironmentDataStore(QObject):
    """Kho dữ liệu môi trường dùng chung giữa trang Phân tích và trang ML/LSTM."""

    data_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._df: pd.DataFrame = generate_synthetic_weather(240, seed=42)
        self.source_name: str = "Mẫu (240)"
        self._seed_counter: int = 42

    @property
    def df(self) -> pd.DataFrame:
        return self._df

    def regenerate_sample(self, n_points: int = 240, seed: Optional[int] = None) -> None:
        if seed is None:
            self._seed_counter += 1
            seed = self._seed_counter
        self._df = generate_synthetic_weather(n_points=n_points, seed=seed)
        self.source_name = f"Mẫu ({n_points})"
        self.data_changed.emit()

    def load_csv(self, file_path: str) -> None:
        loaded = pd.read_csv(file_path, encoding="utf-8-sig")
        if len(loaded) < 20:
            raise ValueError("File CSV cần ít nhất 20 dòng dữ liệu để phân tích và huấn luyện.")
        numeric_cols = loaded.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("File CSV phải chứa ít nhất 1 cột dữ liệu dạng số.")

        self._df = loaded.reset_index(drop=True)
        short_name = file_path.replace("\\", "/").split("/")[-1]
        self.source_name = f"{short_name} ({len(self._df)})"
        self.data_changed.emit()

    def save_csv(self, file_path: str) -> None:
        self._df.to_csv(file_path, index=False, encoding="utf-8-sig")

    def get_numeric_columns(self) -> List[str]:
        return self._df.select_dtypes(include=[np.number]).columns.tolist()

    def get_summary_stats(self) -> List[Dict]:
        stats = []
        for col in self.get_numeric_columns():
            series = self._df[col].dropna()
            if series.empty:
                continue
            stats.append(
                {
                    "column": col,
                    "label": get_column_label(col),
                    "count": int(series.count()),
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                    "min": float(series.min()),
                    "max": float(series.max()),
                }
            )
        return stats


class RealtimeSimulator:
    """Bộ mô phỏng luồng dữ liệu cảm biến thời tiết & độ ẩm theo thời gian thực."""

    def __init__(self, seed: int = 101):
        self._base_seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._base_seed)
        self._step_idx = 0
        self._temp = 28.0
        self._hum = 68.0
        self._pressure = 1012.5

    def step(self) -> Dict:
        idx = self._step_idx
        self._step_idx += 1

        # Biến thiên mượt theo chu kỳ sóng + drift nhỏ + nhiễu nhẹ
        target_temp = 28.5 + 4.8 * np.sin(idx * 0.22) + 1.4 * np.cos(idx * 0.09)
        self._temp = 0.72 * self._temp + 0.28 * target_temp + float(self._rng.normal(0.0, 0.35))
        self._temp = float(np.clip(self._temp, 18.0, 39.5))

        target_hum = 70.0 - 2.4 * (self._temp - 28.5)
        self._hum = 0.70 * self._hum + 0.30 * target_hum + float(self._rng.normal(0.0, 1.1))
        self._hum = float(np.clip(self._hum, 32.0, 96.0))

        target_pres = 1012.5 + 3.2 * np.cos(idx * 0.07)
        self._pressure = 0.82 * self._pressure + 0.18 * target_pres + float(
            self._rng.normal(0.0, 0.25)
        )
        self._pressure = float(np.clip(self._pressure, 998.0, 1026.0))

        # Nhiệt độ cảm nhận đơn giản theo heat index gần đúng
        feels_like = self._temp + 0.08 * max(0.0, self._hum - 55.0) * (self._temp / 30.0)

        if self._temp >= 33.0:
            condition = "Nắng nóng"
        elif self._hum >= 82.0:
            condition = "Ẩm cao"
        elif self._temp >= 27.0:
            condition = "Ấm áp"
        else:
            condition = "Mát mẻ"

        return {
            "time_str": datetime.now().strftime("%H:%M:%S"),
            "temperature": round(self._temp, 2),
            "humidity": round(self._hum, 1),
            "pressure": round(self._pressure, 1),
            "feels_like": round(feels_like, 1),
            "condition": condition,
        }
