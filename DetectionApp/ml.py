from pathlib import Path
import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "alzheimers_disease_data.csv"
SAMPLE = ROOT / "Dataset" / "testData.csv"
MODEL = ROOT / "model" / "dashboard_pipeline.joblib"
FEATURES = [c for c in pd.read_csv(DATASET, nrows=0).columns
            if c not in ("PatientID", "DoctorInCharge", "Diagnosis")]


def read_csv(source, training=False):
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError("The CSV file is empty.")
    required = FEATURES + (["Diagnosis"] if training else [])
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    values = frame[FEATURES].apply(pd.to_numeric, errors="raise").fillna(0)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Features must contain finite numeric values.")
    if training:
        labels = pd.to_numeric(frame["Diagnosis"], errors="raise")
        if set(labels.unique()) != {0, 1} or labels.value_counts().min() < 5 or len(frame) < 32:
            raise ValueError("Training data needs at least 32 records and five examples of each diagnosis (0 and 1).")
        return frame, values, labels.astype(int)
    return frame, values


def preprocessing():
    return Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=25))])


def split(values, labels):
    return train_test_split(values, labels, test_size=0.2, random_state=42, stratify=labels)


def metrics(model, name, features, labels):
    predicted = model.predict(features)
    scores = [accuracy_score(labels, predicted),
              precision_score(labels, predicted, average="macro", zero_division=0),
              recall_score(labels, predicted, average="macro", zero_division=0),
              f1_score(labels, predicted, average="macro", zero_division=0)]
    return {"name": name, "scores": [round(score * 100, 2) for score in scores]}


def train(source=DATASET, model_path=MODEL):
    frame, values, labels = read_csv(source, training=True)
    x_train, x_test, y_train, y_test = split(values, labels)
    estimators = [
        ("knn", KNeighborsClassifier(n_neighbors=3)),
        ("dt", DecisionTreeClassifier(random_state=42)),
        ("rf", RandomForestClassifier(random_state=42, n_jobs=1)),
        ("nb", GaussianNB()),
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("ada", AdaBoostClassifier(random_state=42)),
        ("xgb", XGBClassifier(random_state=42, n_jobs=1)),
    ]
    baseline = Pipeline([("preprocessing", preprocessing()), ("model", KNeighborsClassifier(n_neighbors=3))])
    ensemble = Pipeline([("preprocessing", preprocessing()), ("model", VotingClassifier(estimators=estimators))])
    baseline.fit(x_train, y_train)
    ensemble.fit(x_train, y_train)
    results = [metrics(baseline, "K-Nearest Neighbors", x_test, y_test),
               metrics(ensemble, "Voting ensemble", x_test, y_test)]
    artifact = {"pipeline": ensemble, "metrics": results, "records": len(frame),
                "train": len(x_train), "test": len(x_test)}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=model_path.parent, suffix=".joblib")
    os.close(fd)
    try:
        joblib.dump(artifact, temporary)
        os.replace(temporary, model_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return artifact


def get_model(model_path=MODEL):
    return joblib.load(model_path) if model_path.exists() else train(model_path=model_path)


def predict(source, model_path=MODEL):
    frame, values = read_csv(source)
    artifact = get_model(model_path)
    predictions = artifact["pipeline"].predict(values)
    transformed = artifact["pipeline"].named_steps["preprocessing"].transform(values)
    votes = np.array([estimator.predict(transformed)
                      for estimator in artifact["pipeline"].named_steps["model"].estimators_])
    rows = []
    for index, prediction in enumerate(predictions):
        rows.append({"patient": str(frame["PatientID"].iloc[index]) if "PatientID" in frame else str(index + 1),
                     "age": values["Age"].iloc[index], "mmse": round(values["MMSE"].iloc[index], 2),
                     "positive": bool(prediction), "agreement": int((votes[:, index] == prediction).sum())})
    return rows
