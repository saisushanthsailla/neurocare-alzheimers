from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("index.html", views.index),
    path("UserLogin.html", views.UserLogin, name="UserLogin"),
    path("UserLoginAction", views.UserLoginAction, name="UserLoginAction"),
    path("Register.html", views.Register, name="Register"),
    path("RegisterAction", views.RegisterAction, name="RegisterAction"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("logout/", views.signout, name="logout"),
    path("LoadDataset", views.LoadDataset, name="LoadDataset"),
    path("LoadDatasetAction", views.LoadDatasetAction, name="LoadDatasetAction"),
    path("FeaturesExtraction", views.FeaturesExtraction, name="FeaturesExtraction"),
    path("RunML", views.RunML, name="RunML"),
    path("Predict", views.Predict, name="Predict"),
    path("PredictAction", views.PredictAction, name="PredictAction"),
    path("sample/", views.sample, name="sample"),
]
