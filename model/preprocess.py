"""
Preprocessing utilities for Telco Customer Churn Prediction.
Handles hidden spaces in TotalCharges, missing values, column typing,
and builds a leak-free sklearn ColumnTransformer for scaling & encoding.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES: List[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Churn DataFrame (strip hidden whitespace, cast TotalCharges)."""
    data = df.copy()
    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    # Strip whitespace in object/string columns and convert hidden blanks to NaN
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    for num_col in ["SeniorCitizen", "tenure", "MonthlyCharges"]:
        if num_col in data.columns:
            data[num_col] = pd.to_numeric(data[num_col], errors="coerce")

    return data


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return cleaned X (features) and binary y (1=Yes, 0=No)."""
    cleaned = clean_dataframe(df)
    y = cleaned["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    X = cleaned[ALL_FEATURES].copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free numeric scaling + categorical one-hot encoding pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_single_input(record: dict) -> pd.DataFrame:
    """Validate and convert a single customer dictionary into a 1-row DataFrame."""
    row = {col: record.get(col) for col in ALL_FEATURES}
    df = pd.DataFrame([row])
    return clean_dataframe(df)[ALL_FEATURES]
