# NeuroCare — Alzheimer's Disease Prediction

NeuroCare is a Django research application for analyzing Alzheimer's disease prediction using structured patient records, principal component analysis (PCA), and a majority-voting machine learning ensemble.

## Features

- Secure registration, login, and user-specific research workspaces
- CSV data upload, validation, and dataset preview
- Standardization and 25-component PCA
- Seven-model ensemble and KNN baseline evaluation
- Batch prediction with classifier agreement
- Responsive healthcare dashboard

## Model architecture

The voting ensemble combines K-Nearest Neighbors, Decision Tree, Random Forest, Gaussian Naive Bayes, Logistic Regression, AdaBoost, and XGBoost.

The model uses an 80/20 stratified training/test split. Scaling and PCA are fitted on training data. The dataset contains 2,149 records and 32 input features.

### Held-out test results

| Metric | KNN | Voting ensemble |
| --- | ---: | ---: |
| Accuracy | 70.23% | 81.40% |
| Macro precision | 67.20% | 80.57% |
| Macro recall | 64.16% | 77.71% |
| Macro F1 | 64.72% | 78.74% |

Results were obtained using the bundled project's dataset and fixed random seed.

## Getting started

Use Python 3.13 (the version tested during development).

On Windows, run:

```powershell
.\run.bat
```

Alternatively, create a virtual environment and run the setup commands:

```powershell
python -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-win\Scripts\python.exe manage.py migrate
.\.venv-win\Scripts\python.exe test1.py
.\.venv-win\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

Open http://127.0.0.1:8000, create an account, and follow the dashboard workflow. The model may also be trained from the **Model training** page. The first prediction can automatically train the default model if a saved pipeline is unavailable.

Run the automated tests:

```powershell
.\.venv-win\Scripts\python.exe manage.py test DetectionApp
```

## Dataset

Original dataset source: [Alzheimer's Disease Dataset on Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset).

Training file: `Dataset/alzheimers_disease_data.csv`. Demonstration inputs: `Dataset/testData.csv`.

The application expects 32 numerical feature columns and a binary `Diagnosis` column for training. Test files omit the diagnosis label. Do not upload identifiable patient information to public repositories.

## Technology stack

Python, Django, SQLite, pandas, NumPy, scikit-learn, XGBoost, joblib, HTML, and CSS.

## Research scope

This project is for academic and educational research. Its model outputs require clinical validation before any medical use.
