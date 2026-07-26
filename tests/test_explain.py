import sys
sys.path.insert(0, ".")

import joblib
import pandas as pd
from src.explainability.explain import build_explainer, explain_sessions
from src.models.train import CLASSIFIER_FEATURE_COLS as FEATURE_COLS


def test_low_distinct_entities_does_not_say_many_identities():
    """Regression test: distinct_entities_from_ip_1hr=1 (a single identity,
    the brute_force signature) must never be described as 'many identities'.
    This was a real bug found during development -- the phrase-building
    logic fell through to a generic 'many identities' label whenever the
    value wasn't explicitly > 1, even when the value was 1."""
    clf = joblib.load("models_out/lgb_classifier.joblib")
    le = joblib.load("models_out/label_encoder.joblib")

    row = {c: 0 for c in FEATURE_COLS}
    row.update({
        "auth_failed": 1, "failed_auth_5min": 19,
        "distinct_entities_from_ip_1hr": 1,  # single identity -> brute force
    })
    X = pd.DataFrame([row])[FEATURE_COLS]

    explainer = build_explainer(clf, X)
    rationales = explain_sessions(explainer, clf, le, X, ["brute_force"])

    text = rationales[0]["rationale"]
    assert "many identities" not in text, (
        f"backwards rationale bug regression: got {text!r}"
    )
