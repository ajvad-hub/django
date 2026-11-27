import csv
from datetime import timedelta
from decimal import Decimal

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import redirect, render
from django.utils import timezone

from .forms import PredictionForm
from .ml_model import (
    DATASET_PATH,
    MODEL_PATH,
    forecast_price,
    forecast_series,
    load_market_history,
    load_model_bundle,
)
from .models import Prediction


def _base_context():
    history = load_market_history()
    return {
        "history": history,
        "latest_price": history[-1]["price"] if history else None,
        "latest_date": history[-1]["date"] if history else None,
        "dataset_available": DATASET_PATH.is_file(),
        "model_available": MODEL_PATH.is_file(),
    }


def home(request):
    context = _base_context()
    context["recent_predictions"] = Prediction.objects.all()[:5]
    return render(request, "home.html", context)


def prediction(request):
    form = PredictionForm(request.POST or None)
    today = timezone.localdate()
    form.fields["selected_date"].widget.attrs.update(
        {
            "min": (today + timedelta(days=1)).isoformat(),
            "max": "2040-12-31",
        }
    )
    result = None
    selected_date = None
    if request.method == "POST" and form.is_valid():
        selected_date = form.cleaned_data["selected_date"]
        try:
            bundle = load_model_bundle()
            result = forecast_price(selected_date, bundle)
        except FileNotFoundError as exc:
            form.add_error(None, str(exc))
        except ValueError as exc:
            form.add_error("selected_date", str(exc))
        else:
            record = Prediction.objects.create(
                selected_date=selected_date,
                predicted_price=Decimal(str(result["price_per_10g"])).quantize(
                    Decimal("0.01")
                ),
            )
            result["record_id"] = record.pk
            messages.success(request, "Your estimate has been saved to prediction history.")

    context = _base_context()
    context.update(
        {
            "form": form,
            "result": result,
            "selected_date": selected_date,
        }
    )
    return render(request, "prediction.html", context)


def dashboard(request):
    context = _base_context()
    context["predictions"] = Prediction.objects.all()[:10]
    context["evaluation"] = None
    context["future_forecast"] = []
    try:
        bundle = load_model_bundle()
    except FileNotFoundError:
        pass
    else:
        context["evaluation"] = bundle["evaluation"]
        context["metrics"] = bundle["metrics"]
        context["future_forecast"] = forecast_series(bundle)
        context["model_last_date"] = bundle["last_date"]
    return render(request, "dashboard.html", context)


def history(request):
    return render(
        request,
        "history.html",
        {"predictions": Prediction.objects.all()},
    )


def download_history(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="gold_prediction_history.csv"'
    writer = csv.writer(response)
    writer.writerow(
        ["Selected date", "Predicted price (INR per 10g)", "Created at (IST)"]
    )
    for item in Prediction.objects.all():
        writer.writerow(
            [
                item.selected_date.isoformat(),
                f"{item.predicted_price:.2f}",
                timezone.localtime(item.created_at).isoformat(),
            ]
        )
    return response


def about(request):
    return render(request, "about.html")
