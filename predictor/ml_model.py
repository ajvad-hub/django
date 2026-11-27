from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "ml" / "gold_price_model.joblib"
DATASET_PATH = PROJECT_ROOT / "dataset" / "gold_prices.csv"
TROY_OUNCE_GRAMS = 31.1034768
FORECAST_FEATURES = (
    "year",
    "month",
    "day",
    "day_of_year",
    "day_of_week",
    "trend_index",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "return_lag_10",
    "return_lag_20",
    "rolling_return_mean_5",
    "rolling_return_mean_20",
)
RETURN_REVERSION_DAYS = 5


@lru_cache(maxsize=1)
def load_model_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python ml/train_model.py --download` first."
        )
    bundle = joblib.load(MODEL_PATH)
    required_keys = {
        "model",
        "last_date",
        "history_start",
        "recent_prices",
        "mean_daily_log_return",
        "metrics",
    }
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(
            "The saved model artifact is incomplete. Retrain it with "
            "`python ml/train_model.py --download`."
        )
    bundle["model"].n_jobs = 1
    return bundle


def build_feature_row(target_date, price_history, history_start):
    if len(price_history) < 21:
        raise ValueError("At least 21 historical prices are required to forecast.")
    prices = np.asarray(price_history, dtype=float)
    returns = np.diff(np.log(prices))
    day = pd.Timestamp(target_date)
    start = pd.Timestamp(history_start)
    return pd.DataFrame(
        [
            {
                "year": day.year,
                "month": day.month,
                "day": day.day,
                "day_of_year": day.dayofyear,
                "day_of_week": day.dayofweek,
                "trend_index": (day - start).days,
                "return_lag_1": returns[-1],
                "return_lag_2": returns[-2],
                "return_lag_3": returns[-3],
                "return_lag_5": returns[-5],
                "return_lag_10": returns[-10],
                "return_lag_20": returns[-20],
                "rolling_return_mean_5": returns[-5:].mean(),
                "rolling_return_mean_20": returns[-20:].mean(),
            }
        ],
        columns=FORECAST_FEATURES,
    )


def forecast_price(target_date, bundle):
    """Forecast weekdays recursively; no future observed prices are used."""
    target_date = target_date if isinstance(target_date, date) else target_date.date()
    last_date = date.fromisoformat(bundle["last_date"])
    if target_date <= last_date:
        raise ValueError(
            f"Choose a date after the latest training observation ({last_date:%d %b %Y})."
        )
    if target_date > date(2040, 12, 31):
        raise ValueError(
            "Forecast dates must be on or before December 31, 2040."
        )
    if target_date.weekday() >= 5:
        raise ValueError("Forecast dates must be weekdays.")

    history = list(bundle["recent_prices"])
    forecast_dates = pd.bdate_range(
        start=pd.Timestamp(last_date) + pd.Timedelta(days=1),
        end=pd.Timestamp(target_date),
    )
    if forecast_dates.empty or forecast_dates[-1].date() != target_date:
        raise ValueError("No weekday forecast could be generated for that date.")

    predicted_price = None
    model = bundle["model"]
    for step, forecast_date in enumerate(forecast_dates):
        row = build_feature_row(
            forecast_date.date(), history, bundle["history_start"]
        )
        predicted_log_return = float(model.predict(row)[0])
        model_weight = float(np.exp(-step / RETURN_REVERSION_DAYS))
        predicted_log_return = (
            model_weight * predicted_log_return
            + (1 - model_weight) * bundle["mean_daily_log_return"]
        )
        predicted_price = history[-1] * float(np.exp(predicted_log_return))
        if not np.isfinite(predicted_price) or predicted_price <= 0:
            raise ValueError("The model produced an invalid gold-price estimate.")
        history.append(predicted_price)

    reference_price = float(bundle["recent_prices"][-1])
    return {
        "price_per_10g": predicted_price,
        "price_per_gram": predicted_price / 10,
        "reference_price_per_10g": reference_price,
        "change_percent": (predicted_price - reference_price) / reference_price * 100,
        "movement": (
            "increase"
            if predicted_price > reference_price
            else "decrease"
            if predicted_price < reference_price
            else "stable"
        ),
    }


def load_market_history(limit=180):
    if not DATASET_PATH.is_file():
        return []
    frame = pd.read_csv(DATASET_PATH)
    if "Date" not in frame.columns or "Gold Price" not in frame.columns:
        raise ValueError(
            "dataset/gold_prices.csv must include Date and Gold Price columns. "
            "See README.md for the required format."
        )
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Gold Price"] = pd.to_numeric(frame["Gold Price"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Gold Price"]).sort_values("Date").tail(limit)
    return [
        {"date": day, "price": round(float(price), 2)}
        for day, price in zip(
            frame["Date"].dt.strftime("%Y-%m-%d"),
            frame["Gold Price"],
        )
    ]


def forecast_series(bundle, number_of_weekdays=20):
    last_date = date.fromisoformat(bundle["last_date"])
    end_date = last_date + timedelta(days=number_of_weekdays * 2)
    dates = pd.bdate_range(
        start=pd.Timestamp(last_date) + pd.Timedelta(days=1),
        end=pd.Timestamp(end_date),
    )[:number_of_weekdays]
    if dates.empty:
        return []
    prices = list(bundle["recent_prices"])
    points = []
    for step, forecast_date in enumerate(dates):
        row = build_feature_row(forecast_date.date(), prices, bundle["history_start"])
        predicted_log_return = float(bundle["model"].predict(row)[0])
        model_weight = float(np.exp(-step / RETURN_REVERSION_DAYS))
        predicted_log_return = (
            model_weight * predicted_log_return
            + (1 - model_weight) * bundle["mean_daily_log_return"]
        )
        price = prices[-1] * float(np.exp(predicted_log_return))
        if not np.isfinite(price) or price <= 0:
            raise ValueError("The model produced an invalid gold-price estimate.")
        prices.append(price)
        points.append(
            {"date": forecast_date.strftime("%Y-%m-%d"), "price": round(price, 2)}
        )
    return points
