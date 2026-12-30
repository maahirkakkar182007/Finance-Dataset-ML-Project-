# Finance Credit Risk Project

This project answers all 102 questions from the supplied capstone notebook. The notebook includes executed results, charts, model comparisons and a business recommendation. The Word report summarizes the results.

## Run in VS Code

1. Open this folder in VS Code and install the Python and Jupyter extensions.
2. Create a virtual environment in the VS Code terminal with `python -m venv .venv`.
3. On Windows PowerShell, install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
4. Open `finance_ML_Project_SOLUTIONS.ipynb`, select the Python interpreter in `.venv` as the kernel, and run all cells from the top.

On macOS or Linux use `.venv/bin/python -m pip install -r requirements.txt` after creating the environment. Run the notebook with this folder as the working directory. Python 3.12 or newer is recommended. The first run can take several minutes because the notebook performs cross-validation and grid searches.

The included models were fitted with Python 3.14. To reproduce their environment, use Python 3.14 and install `requirements-tested.txt` in place of `requirements.txt`. Scikit-learn model files should be loaded with the versions used to train them.

## Files

- `finance_credit_risk.csv` is the supplied raw dataset.
- `risk_utils.py` contains reconciliation, feature engineering and reusable preprocessing pipelines.
- `finance_ML_Project_SOLUTIONS.ipynb` contains the 102 worked solutions.
- `Finance_Credit_Risk_Report.docx` contains the project report.
- `outputs/` contains the quality log, missingness, comparison tables, summary and fitted model pipelines. Running the notebook regenerates these files.
- `build_report.py` regenerates the Word report from `outputs/summary.json`.

## Load a saved model

Run from the project folder so that `risk_utils.py` is importable. Only load trusted joblib files.

```python
import joblib
import pandas as pd

model = joblib.load("outputs/loan_default_classifier.pkl")
applicants = pd.read_csv("finance_credit_risk.csv").head(2)
print(model.predict_proba(applicants)[:, 1])
```

The models are educational prototypes trained on synthetic data. Validate decision-time availability, calibration, fairness and out-of-time performance before any operational use.
