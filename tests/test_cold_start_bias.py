import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
from src.models.train import CLASSIFIER_FEATURE_COLS


def test_genuine_new_user_is_not_high_risk():
    """Regression test: a brand-new (cold-start) entity with completely
    benign behavior (no failed auth, no unusual timing, single identity
    per IP) must not score as high-risk. This was a real bug found during
    development -- the classifier only ever saw cold-start rows that
    happened to be attacks during training and learned "new == malicious"
    as a shortcut, blocking every genuine new user. Fixed by injecting
    synthetic benign cold-start examples into training
    (_synthesize_benign_cold_start in train.py)."""
    clf = joblib.load("models_out/lgb_classifier.joblib")
    le = joblib.load("models_out/label_encoder.joblib")

    row = {c: 0 for c in CLASSIFIER_FEATURE_COLS}
    row.update({
        "hour_deviation": 1.0, "is_new_resource": 1, "is_new_source_ip": 1,
        "duration_zscore": 1.0, "is_cold_start": 1,
        "distinct_entities_from_ip_1hr": 1, "distinct_resources_1hr": 1,
    })
    X = np.array([[row[c] for c in CLASSIFIER_FEATURE_COLS]])

    proba = clf.predict_proba(X)[0]
    normal_idx = list(le.classes_).index("normal")
    risk_score = 1 - proba[normal_idx]

    assert risk_score < 0.7, (
        f"genuine new user scored {risk_score:.3f} risk -- cold-start "
        f"false-positive regression"
    )
