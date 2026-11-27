import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "gold_prices.csv"
MODEL_PATH = ROOT / "ml" / "gold_price_model.joblib"
PLOT_PATH = ROOT / "ml" / "model_evaluation.png"
TROY_OUNCE_GRAMS = 31.1034768
FEATURES = [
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
]


def _download_series(data, field, ticker):
    if isinstance(data.columns, pd.MultiIndex):
        selected = data[field]
        if isinstance(selected, pd.DataFrame):
            selected = selected[ticker]
        return selected
    return data[field]


def download_dataset():
    gold = yf.download(
        "GC=F",
        start="2000-01-01",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    exchange = yf.download(
        "INR=X",
        start="2000-01-01",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if gold.empty or exchange.empty:
        raise RuntimeError(
            "Yahoo Finance returned no gold or USD/INR data. Check your internet "
            "connection and try again, or provide the CSV manually."
        )

    gold.index = pd.to_datetime(gold.index).tz_localize(None).normalize()
    exchange.index = pd.to_datetime(exchange.index).tz_localize(None).normalize()
    usd_inr = pd.to_numeric(_download_series(exchange, "Close", "INR=X"), errors="coerce")
    usd_inr = usd_inr.reindex(gold.index).ffill()

    converted = pd.DataFrame(index=gold.index)
    for source_column, target_column in (
        ("Open", "Open Price"),
        ("High", "High Price"),
        ("Low", "Low Price"),
        ("Close", "Closing Price"),
    ):
        usd_per_ounce = pd.to_numeric(
            _download_series(gold, source_column, "GC=F"), errors="coerce"
        )
        converted[target_column] = (
            usd_per_ounce * usd_inr * 10 / TROY_OUNCE_GRAMS
        )
    converted["Gold Price"] = converted["Closing Price"]
    converted.index.name = "Date"
    converted = converted.reset_index()
    converted = converted.dropna(
        subset=["Gold Price", "Open Price", "High Price", "Low Price", "Closing Price"]
    )
    converted["Date"] = pd.to_datetime(converted["Date"]).dt.strftime("%Y-%m-%d")
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    converted[
        ["Date", "Gold Price", "Open Price", "High Price", "Low Price", "Closing Price"]
    ].to_csv(DATASET_PATH, index=False)
    print(
        f"Saved {len(converted)} real observations to {DATASET_PATH} "
        "(INR per 10 grams; Yahoo Finance GC=F and INR=X)."
    )


def read_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Run with --download or see README.md."
        )
    frame = pd.read_csv(DATASET_PATH)
    required = {"Date", "Gold Price"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Gold Price"] = pd.to_numeric(frame["Gold Price"], errors="coerce")
    frame = (
        frame.dropna(subset=["Date", "Gold Price"])
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    if (frame["Gold Price"] <= 0).any():
        raise ValueError("Gold Price values must be positive.")
    return frame


def make_features(frame):
    dates = frame["Date"]
    prices = frame["Gold Price"]
    returns = np.log(prices).diff()
    features = pd.DataFrame(index=frame.index)
    features["year"] = dates.dt.year
    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["day_of_year"] = dates.dt.dayofyear
    features["day_of_week"] = dates.dt.dayofweek
    features["trend_index"] = (dates - dates.min()).dt.days
    for lag in (1, 2, 3, 5, 10, 20):
        features[f"return_lag_{lag}"] = returns.shift(lag)
    features["rolling_return_mean_5"] = returns.shift(1).rolling(5).mean()
    features["rolling_return_mean_20"] = returns.shift(1).rolling(20).mean()
    data = features.copy()
    data["target"] = returns
    data["previous_price"] = prices.shift(1)
    data["target_price"] = prices
    data["Date"] = dates
    return data.dropna().reset_index(drop=True)


def make_model():
    return RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def train_model():
    frame = read_dataset()
    feature_data = make_features(frame)
    if len(feature_data) < 100:
        raise ValueError(
            f"Only {len(feature_data)} usable rows remain after preprocessing; "
            "at least 100 are required for a chronological train/test evaluation."
        )

    split_at = int(len(feature_data) * 0.8)
    train, test = feature_data.iloc[:split_at], feature_data.iloc[split_at:]
    evaluation_model = make_model()
    evaluation_model.fit(train[FEATURES], train["target"])
    predicted_returns = evaluation_model.predict(test[FEATURES])
    test_predictions = test["previous_price"].to_numpy() * np.exp(predicted_returns)
    actual_prices = test["target_price"].to_numpy()
    metrics = {
        "mae": float(mean_absolute_error(actual_prices, test_predictions)),
        "mse": float(mean_squared_error(actual_prices, test_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual_prices, test_predictions))),
        "r2": float(r2_score(actual_prices, test_predictions)),
        "test_rows": int(len(test)),
        "train_rows": int(len(train)),
    }

    final_model = make_model()
    final_model.fit(feature_data[FEATURES], feature_data["target"])
    bundle = {
        "model": final_model,
        "feature_columns": FEATURES,
        "last_date": frame["Date"].iloc[-1].date().isoformat(),
        "history_start": frame["Date"].iloc[0].date().isoformat(),
        "recent_prices": frame["Gold Price"].tail(21).astype(float).tolist(),
        "mean_daily_log_return": float(np.log(frame["Gold Price"]).diff().dropna().mean()),
        "metrics": metrics,
        "evaluation": {
            "dates": test["Date"].dt.strftime("%Y-%m-%d").tolist()[-120:],
            "actual": actual_prices.astype(float).tolist()[-120:],
            "predicted": test_predictions.astype(float).tolist()[-120:],
        },
        "source": "Yahoo Finance: GC=F Gold Futures and INR=X USD/INR",
        "unit": "INR per 10 grams",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)

    plt.figure(figsize=(11, 5))
    plt.plot(test["Date"], actual_prices, label="Actual", linewidth=1.5)
    plt.plot(test["Date"], test_predictions, label="Predicted", linewidth=1.5)
    plt.title("Chronological holdout: actual vs predicted gold price")
    plt.xlabel("Date")
    plt.ylabel("INR per 10 grams")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=140)
    plt.close()

    print(f"Saved trained model to {MODEL_PATH}")
    print(f"Saved evaluation plot to {PLOT_PATH}")
    print(
        "Chronological holdout metrics "
        f"(train={metrics['train_rows']}, test={metrics['test_rows']}): "
        f"MAE={metrics['mae']:.2f}, MSE={metrics['mse']:.2f}, "
        f"RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Yahoo Finance gold/FX data and train the forecasting model."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download GC=F and INR=X from Yahoo Finance before training.",
    )
    args = parser.parse_args()
    if args.download:
        download_dataset()
    train_model()


if __name__ == "__main__":
    main()
