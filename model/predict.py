"""
Inference module for Telco Customer Churn Prediction.
Loads the exported joblib pipeline (`best_model.pkl`) and provides `inference(data)`.
"""

from pathlib import Path
from typing import Dict, Any
import json
import joblib

from model.preprocess import prepare_single_input

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "best_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics_summary.json"

_CACHED_MODEL = None


def load_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if MODEL_PATH.exists():
            try:
                _CACHED_MODEL = joblib.load(MODEL_PATH)
                return _CACHED_MODEL
            except Exception:
                pass
        # Fallback: rebuild tuned XGBoost pipeline if pickle version differs across cloud environments
        import pandas as pd
        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier
        from model.preprocess import split_features_target, build_preprocessor

        csv_path = MODEL_DIR.parent / "data" / "Telco-Customer-Churn.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Exported model not found at {MODEL_PATH} and dataset missing at {csv_path}."
            )
        X, y = split_features_target(pd.read_csv(csv_path))
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=4,
                        learning_rate=0.03,
                        scale_pos_weight=2.0,
                        subsample=1.0,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X, y)
        _CACHED_MODEL = pipe
    return _CACHED_MODEL


def load_metrics_summary() -> Dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def inference(data: Dict[str, Any], threshold: float = 0.5) -> Dict[str, Any]:
    """
    Predict customer churn probability and risk level for a single customer dict.
    """
    model = load_model()
    X_df = prepare_single_input(data)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X_df)[0][1])
    else:
        prob = float(model.predict(X_df)[0])

    pred = int(prob >= threshold)
    if prob >= 0.70:
        risk_level = "High Risk"
    elif prob >= 0.45:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    if pred == 1:
        message = "This customer is at risk of leaving ⚠️"
        retention_tip = (
            "Offer a loyalty discount, 1-year contract upgrade, or proactive tech support outreach."
        )
    else:
        message = "This customer is likely to stay ✅"
        retention_tip = (
            "Maintain engagement with regular value updates and referral rewards."
        )

    return {
        "prediction": pred,
        "churn_label": "Yes" if pred == 1 else "No",
        "churn_probability": round(prob, 4),
        "stay_probability": round(1.0 - prob, 4),
        "risk_level": risk_level,
        "message": message,
        "retention_tip": retention_tip,
    }
