from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn


@dataclass
class ModelResult:
    model_key: str
    model_name: str
    y_test: np.ndarray
    y_pred: np.ndarray
    future_forecast: np.ndarray
    mae: float
    rmse: float
    r2: float
    train_seconds: float
    loss_history: List[float] = field(default_factory=list)


def create_lag_features(values: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    """Tạo cặp dữ liệu chuỗi trượt (X, y) từ mảng 1 chiều."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    xs, ys = [], []
    for i in range(lookback, len(values)):
        xs.append(values[i - lookback : i])
        ys.append(values[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class TimeSeriesLSTM(nn.Module):
    """Mô hình mạng nơ-ron hồi quy LSTM dự báo chuỗi thời gian."""

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.fc(last_step)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return mae, rmse, r2


def _forecast_sklearn(model, last_window: np.ndarray, steps: int) -> np.ndarray:
    window = last_window.astype(np.float32).copy()
    preds = []
    for _ in range(steps):
        next_val = float(model.predict(window.reshape(1, -1))[0])
        preds.append(next_val)
        window = np.roll(window, -1)
        window[-1] = next_val
    return np.asarray(preds, dtype=np.float32)


def _forecast_lstm(model: TimeSeriesLSTM, last_window: np.ndarray, steps: int) -> np.ndarray:
    model.eval()
    window = last_window.astype(np.float32).copy()
    preds = []
    with torch.no_grad():
        for _ in range(steps):
            inp = torch.tensor(window.reshape(1, -1, 1), dtype=torch.float32)
            next_val = float(model(inp).item())
            preds.append(next_val)
            window = np.roll(window, -1)
            window[-1] = next_val
    return np.asarray(preds, dtype=np.float32)


def train_and_evaluate(
    series: Sequence[float],
    models: Optional[List[str]] = None,
    lookback: int = 12,
    forecast_steps: int = 24,
    test_ratio: float = 0.2,
    epochs: int = 35,
    hidden_size: int = 32,
    lr: float = 0.01,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, ModelResult]:
    """Huấn luyện và đánh giá các mô hình Ridge, Random Forest và PyTorch LSTM."""
    if models is None:
        models = ["ridge", "random_forest", "lstm"]
    if not models:
        raise ValueError("Cần chọn ít nhất một mô hình để huấn luyện.")

    raw = np.asarray(series, dtype=np.float64).reshape(-1)
    raw = raw[np.isfinite(raw)]
    if len(raw) < lookback + 10:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(raw)} điểm). Cần tối thiểu {lookback + 10} điểm cho lookback={lookback}."
        )

    split_idx = int(len(raw) * (1.0 - test_ratio))
    split_idx = max(lookback + 2, min(split_idx, len(raw) - 3))

    # Chỉ fit scaler trên tập train để tránh rò rỉ dữ liệu
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(raw[:split_idx].reshape(-1, 1))
    scaled = scaler.transform(raw.reshape(-1, 1)).reshape(-1).astype(np.float32)

    X_all, y_all = create_lag_features(scaled, lookback)
    target_indices = np.arange(lookback, len(scaled))
    train_mask = target_indices < split_idx
    test_mask = ~train_mask

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test_scaled = X_all[test_mask], y_all[test_mask]
    y_test = scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).reshape(-1)
    last_window = scaled[-lookback:]

    results: Dict[str, ModelResult] = {}
    total_models = len(models)

    for m_idx, model_key in enumerate(models):
        if cancel_check and cancel_check():
            break

        base_pct = int(m_idx * 100 / total_models)
        span_pct = 100.0 / total_models

        if model_key == "ridge":
            if progress_cb:
                progress_cb(base_pct, "Ridge...")
            t0 = time.perf_counter()
            reg = Ridge(alpha=1.0)
            reg.fit(X_train, y_train)
            pred_scaled = reg.predict(X_test).astype(np.float32)
            future_scaled = _forecast_sklearn(reg, last_window, forecast_steps)
            elapsed = time.perf_counter() - t0

            y_pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
            future = scaler.inverse_transform(future_scaled.reshape(-1, 1)).reshape(-1)
            mae, rmse, r2 = _compute_metrics(y_test, y_pred)
            results[model_key] = ModelResult(
                model_key=model_key,
                model_name="Ridge",
                y_test=y_test,
                y_pred=y_pred,
                future_forecast=future,
                mae=mae,
                rmse=rmse,
                r2=r2,
                train_seconds=elapsed,
            )
            if progress_cb:
                progress_cb(int((m_idx + 1) * span_pct), "Xong")

        elif model_key == "random_forest":
            if progress_cb:
                progress_cb(base_pct, "Random Forest...")
            t0 = time.perf_counter()
            rf = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=seed,
            )
            rf.fit(X_train, y_train)
            pred_scaled = rf.predict(X_test).astype(np.float32)
            future_scaled = _forecast_sklearn(rf, last_window, forecast_steps)
            elapsed = time.perf_counter() - t0

            y_pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
            future = scaler.inverse_transform(future_scaled.reshape(-1, 1)).reshape(-1)
            mae, rmse, r2 = _compute_metrics(y_test, y_pred)
            results[model_key] = ModelResult(
                model_key=model_key,
                model_name="Random Forest",
                y_test=y_test,
                y_pred=y_pred,
                future_forecast=future,
                mae=mae,
                rmse=rmse,
                r2=r2,
                train_seconds=elapsed,
            )
            if progress_cb:
                progress_cb(int((m_idx + 1) * span_pct), "Xong")

        elif model_key == "lstm":
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = TimeSeriesLSTM(hidden_size=hidden_size)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            X_train_t = torch.tensor(X_train.reshape(-1, lookback, 1), dtype=torch.float32)
            y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
            X_test_t = torch.tensor(X_test.reshape(-1, lookback, 1), dtype=torch.float32)

            loss_history: List[float] = []
            t0 = time.perf_counter()

            model.train()
            for ep in range(1, epochs + 1):
                if cancel_check and cancel_check():
                    break
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs, y_train_t)
                loss.backward()
                optimizer.step()

                loss_val = float(loss.item())
                loss_history.append(loss_val)

                if progress_cb and (ep == 1 or ep % max(1, epochs // 20) == 0 or ep == epochs):
                    pct = int(base_pct + (ep / epochs) * span_pct)
                    progress_cb(pct, f"LSTM {ep}/{epochs}")

            if cancel_check and cancel_check():
                break

            model.eval()
            with torch.no_grad():
                pred_scaled = model(X_test_t).numpy().reshape(-1).astype(np.float32)
            future_scaled = _forecast_lstm(model, last_window, forecast_steps)
            elapsed = time.perf_counter() - t0

            y_pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
            future = scaler.inverse_transform(future_scaled.reshape(-1, 1)).reshape(-1)
            mae, rmse, r2 = _compute_metrics(y_test, y_pred)
            results[model_key] = ModelResult(
                model_key=model_key,
                model_name="LSTM",
                y_test=y_test,
                y_pred=y_pred,
                future_forecast=future,
                mae=mae,
                rmse=rmse,
                r2=r2,
                train_seconds=elapsed,
                loss_history=loss_history,
            )
            if progress_cb:
                progress_cb(int((m_idx + 1) * span_pct), "Xong")
        else:
            raise ValueError(f"Mô hình không được hỗ trợ: {model_key}")

    return results
