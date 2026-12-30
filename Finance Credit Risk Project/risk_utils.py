"""Deterministic input reconciliation and training-only preprocessing."""
import re
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

CATEGORIES = ['employment_type','region','marital_status','education_level','application_channel']
NUMERIC = ['age','years_employed','annual_income','credit_score','existing_loans_count',
 'loan_amount_requested','loan_term_months','interest_rate','debt_to_income_ratio',
 'num_credit_inquiries_last_6m','late_payments_last_12m','collateral_value',
 'num_dependents','account_tenure_years','previous_default_flag','macroeconomic_index']
ENGINEERED = ['loan_to_income','collateral_to_loan','inquiry_debt_interaction',
              'loans_macro_interaction','application_day']
DATE_FORMATS = ['%Y-%m-%d','%d-%m-%Y','%m/%d/%Y','%Y/%m/%d','%d %b %Y','%d/%m/%Y']
EPOCH = pd.Timestamp('2020-01-01')

def parse_income(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    s = re.sub(r'(?i)\b(?:inr|usd|rs\.?|rupees)\b|[$₹£,\s]', '', s)
    try:
        return float(s)
    except ValueError:
        return np.nan

def parse_date(value):
    if pd.isna(value):
        return pd.NaT
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value)
    s = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            pass
    return pd.NaT

def clean_data(raw):
    """Reconcile values without fitting any statistics or dropping rows."""
    d = raw.copy()
    d.columns = d.columns.str.strip().str.lower().str.replace(r'\s+', '_', regex=True)
    for c in NUMERIC:
        if c in d:
            d[c] = d[c].map(parse_income) if c == 'annual_income' else pd.to_numeric(d[c], errors='coerce')
    for c in CATEGORIES:
        if c in d:
            d[c] = d[c].map(lambda x: str(x).strip().title() if pd.notna(x) and str(x).strip() else np.nan)
    d['marital_status'] = d['marital_status'].replace({'Marreid':'Married','Singel':'Single'})
    d['employment_type'] = d['employment_type'].replace({'Self-employed':'Self-Employed'})
    d['education_level'] = d['education_level'].replace({'Post-graduate':'Post-Graduate'})
    d['date_of_application'] = pd.to_datetime(d['date_of_application'].map(parse_date))
    d.loc[~d['age'].between(18,100), 'age'] = np.nan
    d.loc[~d['credit_score'].between(300,900,inclusive='neither'), 'credit_score'] = np.nan
    for c in ['years_employed','annual_income','existing_loans_count','loan_amount_requested',
              'loan_term_months','interest_rate','debt_to_income_ratio','num_credit_inquiries_last_6m',
              'late_payments_last_12m','collateral_value','num_dependents','account_tenure_years']:
        d.loc[d[c] < 0, c] = np.nan
    return d

def prepare_features(raw):
    """Accept raw applicant rows. Targets and identifiers are always excluded."""
    d = clean_data(raw)
    d['loan_to_income'] = d['loan_amount_requested'] / d['annual_income'].where(d['annual_income'] > 0)
    d['collateral_to_loan'] = d['collateral_value'] / d['loan_amount_requested'].where(d['loan_amount_requested'] > 0)
    d['inquiry_debt_interaction'] = d['num_credit_inquiries_last_6m'] * d['debt_to_income_ratio']
    d['loans_macro_interaction'] = d['existing_loans_count'] * d['macroeconomic_index']
    d['application_day'] = (d['date_of_application'] - EPOCH).dt.days
    return d[NUMERIC + ENGINEERED + CATEGORIES].replace([np.inf,-np.inf], np.nan)

class CreditScoreCap(BaseEstimator, TransformerMixin):
    """Learn 1.5-IQR fences on training data only for the credit score."""
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        q1, q3 = X['credit_score'].quantile([.25,.75])
        self.lower_, self.upper_ = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
        return self
    def transform(self, X):
        out = X.copy()
        out['credit_score'] = out['credit_score'].clip(self.lower_, self.upper_)
        return out
    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

def preprocessing(scale=True):
    numeric = Pipeline([('impute',SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('scale',StandardScaler() if scale else 'passthrough')])
    categorical = Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
                            ('encode',OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=False))])
    return Pipeline([('cap',CreditScoreCap()),('columns',ColumnTransformer([
        ('num',numeric,NUMERIC+ENGINEERED),('cat',categorical,CATEGORIES)],
        verbose_feature_names_out=False))])

def model_pipeline(estimator, scale=True):
    return Pipeline([('features',FunctionTransformer(prepare_features,validate=False)),
                     ('prep',preprocessing(scale)),('model',estimator)])

def feature_names(fitted_pipeline):
    return fitted_pipeline.named_steps['prep'].named_steps['columns'].get_feature_names_out()

class BoundedRegressionPipeline(Pipeline):
    """Keep the published credit risk index on its defined 0–100 scale."""
    def predict(self, X, **params):
        return np.clip(super().predict(X, **params), 0, 100)
