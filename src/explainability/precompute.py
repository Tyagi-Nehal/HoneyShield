"""Precomputes risk scores + SHAP explanations for the test set and saves
a dashboard-ready CSV, so the dashboard just reads results instead of
running SHAP live."""

import json
import joblib
import pandas as pd

from .explain import build_explainer, explain_sessions
from ..models.train import CLASSIFIER_FEATURE_COLS as FEATURE_COLS


def precompute(models_dir="models_out", out_path="models_out/dashboard_data.json"):
    clf = joblib.load(f"{models_dir}/lgb_classifier.joblib")
    le = joblib.load(f"{models_dir}/label_encoder.joblib")
    df = pd.read_csv(f"{models_dir}/test_scored.csv")

    X = df[FEATURE_COLS]
    explainer = build_explainer(clf, X)
    rationales = explain_sessions(explainer, clf, le, X, df["predicted_type"].values,
                                   risk_scores=df["risk_score"].values)

    df["rationale"] = [r["rationale"] for r in rationales]
    df["top_features"] = [json.dumps(r["top_features"]) for r in rationales]

    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    df.to_csv(f"{models_dir}/dashboard_data.csv", index=False)
    print(f"Saved {len(df)} scored+explained sessions to {models_dir}/dashboard_data.csv")
    return df


if __name__ == "__main__":
    precompute()
