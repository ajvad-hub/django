from datetime import date

from django import forms
from django.utils import timezone


class PredictionForm(forms.Form):
    selected_date = forms.DateField(
        label="Choose a future weekday",
        widget=forms.DateInput(
            attrs={"type": "date", "class": "form-control form-control-lg"}
        ),
    )

    def clean_selected_date(self):
        selected_date = self.cleaned_data["selected_date"]
        today = timezone.localdate()
        if selected_date <= today:
            raise forms.ValidationError("Choose a date after today.")
        if selected_date > date(2040, 12, 31):
            raise forms.ValidationError(
                "Choose a date on or before December 31, 2040."
            )
        if selected_date.weekday() >= 5:
            raise forms.ValidationError(
                "Choose a weekday because the source gold-futures data is recorded on trading days."
            )
        return selected_date
