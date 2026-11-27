# Future Gold Price Prediction System Using Date

A Django application that estimates future weekday gold-futures closing prices from historical observations. Estimates are shown in Indian rupees per gram and per 10 grams, saved in SQLite, and visualized with Chart.js.

## Data source, currency, and limitations

The training script downloads actual daily market observations from Yahoo Finance via `yfinance`:

- `GC=F`: COMEX gold futures, quoted in USD per troy ounce.
- `INR=X`: USD/INR exchange-rate history.

It converts each OHLC field into INR per 10 grams using:

`USD price per troy ounce × INR per USD × 10 ÷ 31.1034768`

The generated `dataset/gold_prices.csv` has `Date`, `Gold Price`, `Open Price`, `High Price`, `Low Price`, and `Closing Price` columns. All price columns are INR per 10 grams; `Gold Price` is the closing-price target. These are futures-derived values, not Indian retail/spot quotes, and Yahoo Finance access and terms may change.

Predictions are estimates from historical data, not financial advice or guaranteed future market prices. Taxes, local premiums, jewellery charges, future exchange rates, and market events are not modeled.

## Windows setup (Visual Studio Code terminal)

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python ml\train_model.py --download
python manage.py migrate
python manage.py runserver
```

Open `http://127.0.0.1:8000/`. Admin is at `http://127.0.0.1:8000/admin/`; create an admin user with `python manage.py createsuperuser`.

The training command needs internet access to Yahoo Finance. To train from an existing CSV instead, put it at `dataset\gold_prices.csv` in the required format and run `python ml\train_model.py`. The trainer validates and cleans dates/prices, removes duplicate dates, and sorts observations chronologically. At least 100 usable feature rows are required.

## Model and time-series handling

The Random Forest predicts daily log returns using year, month, day, day of year, weekday, a calendar trend index, lagged returns (1, 2, 3, 5, 10, and 20 observations), and trailing return means over the previous 5 and 20 observations. The estimated return is applied to the previous close to obtain the estimated price. Rolling features are shifted so the target day's observed price is never included.

The newest 20% of feature rows are held out in date order (no random shuffle). MAE, MSE, RMSE, and R² describe one-step holdout estimates where historical prior closes are available. The final model is refit on all rows and saved with Joblib at `ml/gold_price_model.joblib`.

For a future selected weekday, the application predicts each weekday from the latest observation through the chosen date recursively. Each predicted close is appended to the lag history and used for the next step; future actual prices are never inputs. The model's influence on forecast log returns gradually decays over the first several forecast days toward the historical mean daily log return, preventing recent short-term return patterns from compounding unchanged for years. Weekends are excluded, but exchange holidays are not modeled. The date picker accepts dates through December 31, 2040. Forecasts far beyond the latest observations are highly uncertain: recursive errors compound, and the model does not account for future market or currency changes. The dashboard's historical/future line is a short illustrative recursive projection.

## Main project files

- `gold_prediction/settings.py`, `gold_prediction/urls.py`: Django configuration and root routes.
- `predictor/models.py`, `forms.py`, `views.py`, `admin.py`: saved predictions, validation, pages, export, and admin.
- `predictor/ml_model.py`: model loading, recursive forecasts, and historical chart data.
- `ml/train_model.py`: Yahoo Finance data preparation, chronological evaluation, model/plot artifact generation.
- `templates/`, `static/`: Bootstrap pages, gold-themed CSS, and Chart.js interactions.
- `dataset/gold_prices.csv`: created by the download command; not fabricated or committed as sample data.

```text
manage.py
gold_prediction/          Django settings, root URLs, and WSGI entry point
predictor/                Prediction model, form, views, admin, and ML integration
predictor/migrations/     SQLite schema migration
ml/train_model.py         Data download, preprocessing, training, and evaluation
ml/                      Joblib model and evaluation plot are generated here
dataset/                  Historical CSV is generated here
templates/                Home, prediction, dashboard, history, and about pages
static/css/style.css      Responsive gold-and-black styles
static/js/script.js       Loading feedback and Chart.js charts
requirements.txt          Python dependencies
```

For a non-local deployment, set a private `DJANGO_SECRET_KEY`, `DJANGO_DEBUG=0`, and `DJANGO_ALLOWED_HOSTS`; configure HTTPS and other production settings before exposing the service. On Render, set the Build Command to `pip install -r requirements.txt && python manage.py migrate --noinput` and the Start Command to `gunicorn gold_prediction.wsgi:application` so database migrations run before the service starts. The trained `ml/gold_price_model.joblib` artifact must be included in the deployed source; it is not regenerated automatically on Render. This specific artifact is included while other `*.joblib` files remain ignored.
