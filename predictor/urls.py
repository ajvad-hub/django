from django.urls import path

from . import views


urlpatterns = [
    path("", views.home, name="home"),
    path("predict/", views.prediction, name="prediction"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("history/", views.history, name="history"),
    path("history.csv", views.download_history, name="download_history"),
    path("about/", views.about, name="about"),
]
