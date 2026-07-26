"""SHAP feature attribution converted into a short analyst-readable rationale."""

import numpy as np
import pandas as pd
import shap

FEATURE_LABELS = {
    "auth_failed": "authentication failure",
    "hour_deviation": "unusual access hour",
    "geo_distance_km": "geo-velocity / distant location",
    "is_new_resource": "access to a resource never used before",
    "is_new_source_ip": "unrecognized source IP",
    "is_fingerprint_mismatch": "device fingerprint mismatch",
    "duration_zscore": "abnormal session duration",
    "n_commands": "unusual number of commands executed",
    "has_privileged_command": "privileged command executed",
    "baseline_resource_diversity": "atypical baseline resource diversity for this entity",
    "is_cold_start": "no prior history for this entity (cold start)",
    "failed_auth_5min": "burst of failed logins in a short window",
    "distinct_entities_from_ip_1hr": "many identities from one source IP",
    "distinct_resources_1hr": "rapid access across many resources",
    "gateway_mismatch": "unrecognized network gateway",
    "rtt_deviation": "abnormal network round-trip latency",
    "accessed_honeytoken": "accessed a honeytoken decoy resource (near-certain compromise)",
}


def build_explainer(clf, X_background: pd.DataFrame):
    return shap.TreeExplainer(clf)


def _build_phrases(top):
    phrases = []
    for feat_name, shap_val, feat_val in top:
        label = FEATURE_LABELS.get(feat_name, feat_name)
        if feat_name == "geo_distance_km" and feat_val > 0:
            phrases.append(f"{label} ({feat_val:.0f} km from baseline)")
        elif feat_name == "failed_auth_5min" and feat_val > 0:
            phrases.append(f"{label} ({int(feat_val)} failures)")
        elif feat_name == "distinct_entities_from_ip_1hr" and feat_val > 1:
            phrases.append(f"{label} ({int(feat_val)} identities)")
        elif feat_name == "distinct_entities_from_ip_1hr" and feat_val <= 1:
            phrases.append("repeated attempts against a single identity from one source IP")
        elif feat_name == "distinct_resources_1hr" and feat_val > 1:
            phrases.append(f"{label} ({int(feat_val)} resources/hr)")
        elif feat_name == "distinct_resources_1hr" and feat_val <= 1:
            phrases.append("access concentrated on a single resource")
        else:
            phrases.append(label)
    return phrases


def explain_sessions(explainer, clf, le, X: pd.DataFrame, pred_labels, risk_scores=None, top_k=3):
    shap_values = explainer.shap_values(X)
    class_names = list(le.classes_)
    normal_idx = class_names.index("normal")

    rationales = []
    for i in range(len(X)):
        pred_class = pred_labels[i]

        if "accessed_honeytoken" in X.columns and X.iloc[i]["accessed_honeytoken"] == 1:
            rationales.append({
                "rationale": "Accessed a honeytoken decoy resource that no legitimate "
                             "user has any reason to touch \u2014 treated as a near-certain "
                             "compromise indicator, independent of all other signals.",
                "top_features": [{"feature": "accessed_honeytoken", "contribution": 1.0,
                                   "value": 1.0}],
            })
            continue

        if pred_class == "normal":
            risk = risk_scores[i] if risk_scores is not None else 0.0
            if risk < 0.6:
                rationales.append({"rationale": "No anomaly indicators triggered.",
                                    "top_features": []})
                continue
            # High blended risk despite the classifier's own top guess being
            # "normal" -- usually means the unsupervised IsolationForest
            # flagged something the classifier wasn't confident enough to
            # attribute to a specific attack type. Explain using the
            # features that pushed hardest AWAY from "normal" (most negative
            # SHAP contribution to the normal class) instead of silently
            # telling the analyst nothing is wrong when the score says
            # otherwise.
            row_shap = (shap_values[normal_idx][i] if isinstance(shap_values, list)
                        else shap_values[i, :, normal_idx])
            feat_contribs = list(zip(X.columns, -row_shap, X.iloc[i].values))
            feat_contribs = [f for f in feat_contribs if f[1] > 0]
            feat_contribs.sort(key=lambda x: -x[1])
            top = feat_contribs[:top_k]
            phrases = _build_phrases(top)
            rationale = (
                ("Elevated risk score despite not matching a specific known attack "
                 "pattern confidently \u2014 flagged for: " + " + ".join(phrases) + ". "
                 "Recommend manual review.") if phrases else
                "Elevated risk score from the unsupervised anomaly layer despite no "
                "single attack pattern matching confidently. Recommend manual review."
            )
            rationales.append({
                "rationale": rationale,
                "top_features": [{"feature": f[0], "contribution": round(float(f[1]), 4),
                                   "value": float(f[2])} for f in top],
            })
            continue

        class_idx = class_names.index(pred_class) if pred_class in class_names else 0

        if isinstance(shap_values, list):
            row_shap = shap_values[class_idx][i]
        else:
            row_shap = shap_values[i, :, class_idx]

        feat_contribs = list(zip(X.columns, row_shap, X.iloc[i].values))
        feat_contribs = [f for f in feat_contribs if f[1] > 0]
        feat_contribs.sort(key=lambda x: -x[1])
        top = feat_contribs[:top_k]
        phrases = _build_phrases(top)

        rationale = "Flagged due to " + " + ".join(phrases) + "." if phrases else \
            "Flagged due to a combination of minor deviations from baseline behavior."

        rationales.append({
            "rationale": rationale,
            "top_features": [{"feature": f[0], "contribution": round(float(f[1]), 4),
                               "value": float(f[2])} for f in top],
        })
    return rationales
