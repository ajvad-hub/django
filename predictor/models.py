from django.db import models


class Prediction(models.Model):
    selected_date = models.DateField()
    predicted_price = models.DecimalField(
        max_digits=14,
        decimal_places=2,
        help_text="Estimated gold price in INR per 10 grams.",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    @property
    def predicted_price_per_gram(self):
        return self.predicted_price / 10

    def __str__(self):
        return f"{self.selected_date}: INR {self.predicted_price:,.2f} per 10 g"
