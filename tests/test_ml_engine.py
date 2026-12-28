import math
import unittest

import numpy as np

from data_manager import generate_synthetic_weather
from ml_engine import train_and_evaluate


class TestMLEngine(unittest.TestCase):
    def test_generate_synthetic_weather(self) -> None:
        df = generate_synthetic_weather(n_points=180, seed=7)
        self.assertEqual(len(df), 180)
        self.assertListEqual(
            list(df.columns),
            ["timestamp", "temperature", "humidity", "pressure"],
        )
        self.assertTrue((df["temperature"] >= 16.0).all() and (df["temperature"] <= 40.0).all())
        self.assertTrue((df["humidity"] >= 30.0).all() and (df["humidity"] <= 98.0).all())
        self.assertTrue((df["pressure"] >= 995.0).all() and (df["pressure"] <= 1028.0).all())

    def test_train_and_evaluate_all_models(self) -> None:
        df = generate_synthetic_weather(n_points=120, seed=42)
        series = df["temperature"].to_numpy(dtype=np.float64)

        results = train_and_evaluate(
            series=series,
            models=["ridge", "random_forest", "lstm"],
            lookback=8,
            forecast_steps=10,
            test_ratio=0.2,
            epochs=15,
            hidden_size=16,
            seed=42,
        )

        self.assertSetEqual(set(results.keys()), {"ridge", "random_forest", "lstm"})
        for key, res in results.items():
            self.assertEqual(len(res.future_forecast), 10, f"Wrong horizon for {key}")
            self.assertEqual(len(res.y_test), len(res.y_pred), f"Length mismatch for {key}")
            self.assertTrue(math.isfinite(res.mae), f"Non-finite MAE for {key}")
            self.assertTrue(math.isfinite(res.rmse), f"Non-finite RMSE for {key}")
            self.assertTrue(math.isfinite(res.r2), f"Non-finite R2 for {key}")
            self.assertGreaterEqual(res.train_seconds, 0.0)

        lstm_losses = results["lstm"].loss_history
        self.assertEqual(len(lstm_losses), 15)
        self.assertLess(
            lstm_losses[-1],
            lstm_losses[0],
            "LSTM training loss should decrease over epochs",
        )


if __name__ == "__main__":
    unittest.main()
