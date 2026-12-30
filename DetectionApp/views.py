import io
import pandas as pd
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from .models import ResearchProfile
from django.http import FileResponse
from django.shortcuts import render, redirect
from django.views.decorators.http import require_POST
from . import ml


def index(request):
    return render(request, "index.html")


def UserLogin(request):
    return render(request, "UserLogin.html")


@require_POST
def UserLoginAction(request):
    user = authenticate(request, username=request.POST.get("t1"), password=request.POST.get("t2"))
    if user is None:
        messages.error(request, "Invalid username or password.")
        return redirect("UserLogin")
    login(request, user)
    return redirect("dashboard")


def Register(request):
    return render(request, "Register.html")


@require_POST
def RegisterAction(request):
    username = request.POST.get("t1", "").strip()
    password = request.POST.get("t2", "")
    email = request.POST.get("t4", "").strip()
    try:
        if not username or User.objects.filter(username=username).exists():
            raise ValidationError("Please choose a unique username.")
        user = User(username=username, email=email)
        user.full_clean(exclude=["password"])
        validate_password(password, user)
        user.set_password(password)
        profile = ResearchProfile(contact=request.POST.get("t3", "").strip(), address=request.POST.get("t5", "").strip())
        profile.full_clean(exclude=["user"])
        with transaction.atomic():
            user.save()
            profile.user = user
            profile.save()
    except IntegrityError:
        messages.error(request, "Please choose a unique username.")
        return redirect("Register")
    except ValidationError as exc:
        for message in exc.messages:
            messages.error(request, message)
        return redirect("Register")
    login(request, user)
    return redirect("dashboard")


@require_POST
def signout(request):
    logout(request)
    return redirect("index")


def dataset_path(request):
    name = request.session.get("training_file")
    if name:
        path = ml.ROOT / "model" / "uploads" / name
        if path.is_file():
            return path
    return ml.DATASET


def model_path(request):
    custom = ml.ROOT / "model" / "uploads" / f"user-{request.user.pk}.joblib"
    return custom if custom.exists() else ml.MODEL


def summary(request):
    frame, values, labels = ml.read_csv(dataset_path(request), training=True)
    return {"records": len(frame), "features": len(ml.FEATURES), "positive": int(labels.sum()),
            "negative": int((labels == 0).sum()), "components": 25,
            "dataset_name": dataset_path(request).name}


@login_required(login_url="UserLogin")
def dashboard(request):
    context = summary(request)
    if model_path(request).exists():
        context["metrics"] = ml.get_model(model_path(request))["metrics"]
    return render(request, "UserScreen.html", context)


@login_required(login_url="UserLogin")
def LoadDataset(request):
    frame, _, _ = ml.read_csv(dataset_path(request), training=True)
    return render(request, "LoadDataset.html", {**summary(request), "columns": frame.columns.tolist(),
                   "rows": frame.head(12).values.tolist()})


@login_required(login_url="UserLogin")
@require_POST
def LoadDatasetAction(request):
    try:
        upload = request.FILES["t1"]
        if upload.size > 10 * 1024 * 1024:
            raise ValueError("Choose a CSV smaller than 10 MB.")
        content = upload.read()
        ml.read_csv(io.BytesIO(content), training=True)
        folder = ml.ROOT / "model" / "uploads"
        folder.mkdir(exist_ok=True)
        name = f"user-{request.user.pk}.csv"
        (folder / name).write_bytes(content)
        request.session["training_file"] = name
        messages.success(request, "Training dataset uploaded.")
    except (KeyError, ValueError, pd.errors.ParserError, UnicodeError) as exc:
        messages.error(request, str(exc))
    return redirect("LoadDataset")


@login_required(login_url="UserLogin")
def FeaturesExtraction(request):
    _, values, labels = ml.read_csv(dataset_path(request), training=True)
    x_train, x_test, _, _ = ml.split(values, labels)
    transform = ml.preprocessing().fit(x_train)
    variance = round(sum(transform.named_steps["pca"].explained_variance_ratio_) * 100, 2)
    return render(request, "Features.html", {**summary(request), "train": len(x_train), "test": len(x_test), "variance": variance})


@login_required(login_url="UserLogin")
def RunML(request):
    if request.method == "POST":
        try:
            destination = ml.ROOT / "model" / "uploads" / f"user-{request.user.pk}.joblib"
            artifact = ml.train(dataset_path(request), destination)
            messages.success(request, "Training completed successfully.")
        except (ValueError, OSError) as exc:
            messages.error(request, str(exc))
            return redirect("RunML")
    else:
        artifact = ml.get_model(model_path(request)) if model_path(request).exists() else None
    return render(request, "Training.html", {"artifact": artifact})


@login_required(login_url="UserLogin")
def Predict(request):
    return render(request, "Predict.html")


@login_required(login_url="UserLogin")
@require_POST
def PredictAction(request):
    try:
        if request.POST.get("sample"):
            source = ml.SAMPLE
        else:
            upload = request.FILES["t1"]
            if upload.size > 10 * 1024 * 1024:
                raise ValueError("Choose a CSV smaller than 10 MB.")
            source = io.BytesIO(upload.read())
        rows = ml.predict(source, model_path(request))
        return render(request, "Predict.html", {"rows": rows, "total": len(rows),
                      "positive": sum(row["positive"] for row in rows)})
    except (KeyError, ValueError, OSError, UnicodeError) as exc:
        messages.error(request, str(exc))
        return redirect("Predict")


@login_required(login_url="UserLogin")
def sample(request):
    return FileResponse(ml.SAMPLE.open("rb"), as_attachment=True, filename="testData.csv")
