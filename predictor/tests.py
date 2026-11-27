from datetime import date, timedelta
from unittest.mock import Mock
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase
from django.urls import reverse
from django.utils import timezone
import numpy as np

from .forms import PredictionForm
from .ml_model import build_feature_row, forecast_price
from .models import Prediction


class PredictionFormTests(SimpleTestCase):
    def test_future_weekday_is_accepted_and_weekend_is_rejected(self):
        selected = timezone.localdate() + timedelta(days=1)
        while selected.weekday() >= 5:
            selected += timedelta(days=1)
        self.assertTrue(PredictionForm({"selected_date": selected.isoformat()}).is_valid())

        weekend = selected + timedelta(days=1)
        while weekend.weekday() < 5:
            weekend += timedelta(days=1)
        form = PredictionForm({"selected_date": weekend.isoformat()})
        self.assertFalse(form.is_valid())

    def test_future_date_in_2040_is_accepted_and_2041_is_rejected(self):
        form_2040 = PredictionForm({"selected_date": "2040-01-03"})
        self.assertTrue(form_2040.is_valid(), form_2040.errors)

        form_2041 = PredictionForm({"selected_date": "2041-01-02"})
        self.assertFalse(form_2041.is_valid())


class PredictionViewTests(TestCase):
    @patch("predictor.views.forecast_price")
    @patch("predictor.views.load_model_bundle")
    def test_successful_forecast_is_saved(self, load_bundle, forecast):
        selected = timezone.localdate() + timedelta(days=1)
        while selected.weekday() >= 5:
            selected += timedelta(days=1)
        load_bundle.return_value = {"model": object()}
        forecast.return_value = {
            "price_per_10g": 12345.67,
            "price_per_gram": 1234.567,
            "reference_price_per_10g": 12000.0,
            "change_percent": 2.88,
            "movement": "increase",
        }

        response = self.client.post(
            reverse("prediction"),
            {"selected_date": selected.isoformat()},
        )

        self.assertEqual(response.status_code, 200)
        saved = Prediction.objects.get()
        self.assertEqual(saved.selected_date, selected)
        self.assertEqual(str(saved.predicted_price), "12345.67")


class ForecastFeatureTests(SimpleTestCase):
    def test_feature_row_uses_only_prior_prices_and_calendar_fields(self):
        history = [float(value) for value in range(1, 21)]
        history.append(21.0)
        row = build_feature_row(date(2025, 1, 6), history, "2024-01-01")

        self.assertAlmostEqual(row.loc[0, "return_lag_1"], np.log(21 / 20))
        self.assertAlmostEqual(row.loc[0, "return_lag_20"], np.log(2 / 1))
        self.assertEqual(row.loc[0, "year"], 2025)

    def test_future_forecast_recursively_uses_estimates(self):
        model = Mock()
        model.predict.side_effect = [[0.01], [0.01]]
        long_run_return = 0.001
        bundle = {
            "model": model,
            "last_date": "2025-01-03",
            "history_start": "2024-01-01",
            "recent_prices": [float(value) for value in range(80, 101)],
            "mean_daily_log_return": long_run_return,
        }

        result = forecast_price(date(2025, 1, 7), bundle)

        expected_second_return = (
            np.exp(-1 / 5) * 0.01 + (1 - np.exp(-1 / 5)) * long_run_return
        )
        self.assertAlmostEqual(
            result["price_per_10g"],
            100 * np.exp(0.01 + expected_second_return),
            places=8,
        )
        first_row = model.predict.call_args_list[0].args[0]
        second_row = model.predict.call_args_list[1].args[0]
        self.assertAlmostEqual(first_row.loc[0, "return_lag_1"], np.log(100 / 99))
        self.assertAlmostEqual(second_row.loc[0, "return_lag_1"], 0.01)
