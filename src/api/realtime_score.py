"""Real-time scoring API. Scores one session on demand instead of the
batch pipeline used elsewhere in this repo -- demonstrates the near-real-time
detection requirement from the problem statement.

Structurally mirrors the author's Campus Fortress project
(github.com/Tyagi-Nehal/Campus-Fortress): a single POST endpoint that takes
raw session data, maintains a short in-memory history per entity/IP (like
Campus Fortress's USER_HISTORY dict), and returns a JSON risk decision with
a plain-English explanation list and a tiered action recommendation.

Run with: uvicorn src.api.realtime_score:app --reload
"""

import time
from collections import defaultdict
from datetime import datetime
from math import radians, sin, cos, sqrt, atan2

import joblib
import numpy as np
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..models.train import ISO_FEATURE_COLS, CLASSIFIER_FEATURE_COLS
from ..data_gen.entities import HONEYTOKEN_RESOURCE

app = FastAPI(title="Behavioral Anomaly Detection - Real-Time Scoring API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

MODELS_DIR = "models_out"
iso = joblib.load(f"{MODELS_DIR}/iso_forest.joblib")
clf = joblib.load(f"{MODELS_DIR}/lgb_classifier.joblib")
le = joblib.load(f"{MODELS_DIR}/label_encoder.joblib")
baselines = joblib.load(f"{MODELS_DIR}/entity_baselines.joblib")
explainer = shap.TreeExplainer(clf)

# short-term in-memory history for windowed features, mirroring Campus
# Fortress's USER_HISTORY pattern -- in production this would be a shared
# store (Redis/feature store), not process-local memory.
RECENT_AUTH_FAILS = defaultdict(list)      # entity_id -> [timestamps]
RECENT_IP_ENTITIES = defaultdict(list)     # source_ip -> [(ts, entity_id)]
RECENT_ENTITY_RESOURCES = defaultdict(list)  # entity_id -> [(ts, resource)]

POP_DEFAULT = {"typical_hour_mean": 13.0, "typical_hour_std": 6.0,
               "duration_mean": 10.0, "duration_std": 8.0}


class SessionEvent(BaseModel):
    entity_id: str
    entity_type: str = "user"
    source_ip: str
    gateway_ip: str = ""
    rtt_ms: float = 20.0
    geo_lat: float
    geo_lon: float
    resource_accessed: str
    auth_success: bool
    session_duration_min: float
    device_fingerprint: str
    command_sequence: list[str] = []


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))


def _prune(events, now, window_seconds):
    return [e for e in events if now - (e if isinstance(e, float) else e[0]) <= window_seconds]


@app.post("/api/v1/score")
async def score_session(event: SessionEvent):
    now = time.time()
    hour = datetime.now().hour

    b = baselines.get(event.entity_id)
    is_cold_start = b is None or b["n_history_sessions"] < 3

    if b is not None:
        hour_dev = abs(hour - b["typical_hour_mean"]) / b["typical_hour_std"]
        geo_dist = haversine_km(event.geo_lat, event.geo_lon, b["home_lat"], b["home_lon"])
        new_resource = int(event.resource_accessed not in b["usual_resources"])
        new_ip = int(event.source_ip not in b["usual_ips"])
        fp_mismatch = int(event.device_fingerprint != b["usual_fingerprint"])
        duration_z = abs(event.session_duration_min - b["duration_mean"]) / b["duration_std"]
        resource_diversity = b["resource_diversity"]
        gateway_mismatch = int(event.gateway_ip != b.get("usual_gateway"))
        rtt_dev = abs(event.rtt_ms - b.get("rtt_mean", 20.0)) / b.get("rtt_std", 10.0)
    else:
        hour_dev = abs(hour - POP_DEFAULT["typical_hour_mean"]) / POP_DEFAULT["typical_hour_std"]
        geo_dist, new_resource, new_ip, fp_mismatch, resource_diversity = 0.0, 1, 1, 0, 0
        duration_z = abs(event.session_duration_min - POP_DEFAULT["duration_mean"]) / POP_DEFAULT["duration_std"]
        gateway_mismatch = 1
        rtt_dev = 0.0

    # update rolling windows, then compute counts from them
    RECENT_AUTH_FAILS[event.entity_id] = _prune(RECENT_AUTH_FAILS[event.entity_id], now, 300)
    if not event.auth_success:
        RECENT_AUTH_FAILS[event.entity_id].append(now)
    failed_auth_5min = len(RECENT_AUTH_FAILS[event.entity_id])

    RECENT_IP_ENTITIES[event.source_ip] = _prune(RECENT_IP_ENTITIES[event.source_ip], now, 3600)
    RECENT_IP_ENTITIES[event.source_ip].append((now, event.entity_id))
    distinct_entities_ip = len({e for _, e in RECENT_IP_ENTITIES[event.source_ip]})

    RECENT_ENTITY_RESOURCES[event.entity_id] = _prune(RECENT_ENTITY_RESOURCES[event.entity_id], now, 3600)
    RECENT_ENTITY_RESOURCES[event.entity_id].append((now, event.resource_accessed))
    distinct_resources = len({r for _, r in RECENT_ENTITY_RESOURCES[event.entity_id]})

    has_priv_cmd = int(any(c in ["grant_privilege", "revoke_privilege", "delete", "config_change"]
                            for c in event.command_sequence))

    features = {
        "auth_failed": int(not event.auth_success),
        "hour_deviation": hour_dev,
        "geo_distance_km": geo_dist,
        "is_new_resource": new_resource,
        "is_new_source_ip": new_ip,
        "is_fingerprint_mismatch": fp_mismatch,
        "duration_zscore": duration_z,
        "n_commands": len(event.command_sequence),
        "has_privileged_command": has_priv_cmd,
        "baseline_resource_diversity": resource_diversity,
        "is_cold_start": int(is_cold_start),
        "failed_auth_5min": failed_auth_5min,
        "distinct_entities_from_ip_1hr": distinct_entities_ip,
        "distinct_resources_1hr": distinct_resources,
        "gateway_mismatch": gateway_mismatch,
        "rtt_deviation": rtt_dev,
        "accessed_honeytoken": int(event.resource_accessed == HONEYTOKEN_RESOURCE),
    }
    X_iso = np.array([[features[c] for c in ISO_FEATURE_COLS]])
    X_clf = np.array([[features[c] for c in CLASSIFIER_FEATURE_COLS]])

    iso_score = -iso.score_samples(X_iso)[0]
    proba = clf.predict_proba(X_clf)[0]
    normal_idx = list(le.classes_).index("normal")
    risk_score = 1 - proba[normal_idx]
    blended = 0.5 * risk_score + 0.5 * iso_score if is_cold_start else 0.85 * risk_score + 0.15 * iso_score
    blended = float(np.clip(blended, 0, 1))

    pred_idx = int(np.argmax(proba))
    predicted_type = le.inverse_transform([pred_idx])[0]

    if failed_auth_5min >= 4 and distinct_entities_ip == 1 and not event.auth_success:
        predicted_type = "brute_force"
    elif fp_mismatch == 1 and geo_dist < 50:
        predicted_type = "device_spoofing"
    elif geo_dist > 800 and not is_cold_start:
        predicted_type = "impossible_travel"

    shap_vals = explainer.shap_values(X_clf)
    class_idx = list(le.classes_).index(predicted_type) if predicted_type in le.classes_ else pred_idx
    row_shap = shap_vals[0, :, class_idx] if not isinstance(shap_vals, list) else shap_vals[class_idx][0]
    contribs = sorted(zip(CLASSIFIER_FEATURE_COLS, row_shap), key=lambda x: -x[1])[:3]
    explanations = [f"{name} contributed {val:.3f}" for name, val in contribs if val > 0]

    if event.resource_accessed == HONEYTOKEN_RESOURCE:
        blended = 1.0
        predicted_type = "honeytoken_access"
        explanations = ["Accessed a honeytoken decoy resource -- near-certain "
                         "compromise, independent of all other signals."]

    if blended <= 0.3:
        action = "ALLOW"
    elif blended <= 0.7:
        action = "REVIEW"
    else:
        action = "BLOCK"

    return {
        "entity_id": event.entity_id,
        "risk_score": round(blended, 4),
        "predicted_type": predicted_type if blended > 0.3 else "normal",
        "action": action,
        "is_cold_start": bool(is_cold_start),
        "explanations": explanations,
    }


@app.get("/api/v1/health")
async def health():
    return {"status": "ok"}
