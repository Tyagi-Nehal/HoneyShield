import sys
sys.path.insert(0, ".")

import pandas as pd
from src.models.features import haversine_km, compute_features, build_entity_baselines


def test_haversine_zero_distance():
    assert haversine_km(12.97, 77.59, 12.97, 77.59) == 0


def test_haversine_known_distance():
    # Bengaluru to Mumbai, roughly ~840km
    d = haversine_km(12.9716, 77.5946, 19.0760, 72.8777)
    assert 800 < d < 900


def test_cold_start_entity_gets_flagged():
    df = pd.DataFrame([{
        "session_id": "s1", "entity_id": "usr-new", "entity_type": "user",
        "resource_accessed": "/api/x", "auth_method": "password",
        "source_ip": "1.2.3.4", "device_fingerprint": "fp1", "geo_lat": 12.9,
        "geo_lon": 77.6, "session_duration_min": 5.0, "auth_success": True,
        "timestamp": "2026-01-01T10:00:00", "command_sequence_str": "",
        "label": "normal", "anomaly_type": None,
    }])
    feats = compute_features(df, baselines={})  # no baseline -> cold start
    assert feats.iloc[0]["is_cold_start"] == 1


def test_known_entity_baseline_reduces_deviation():
    train = pd.DataFrame([{
        "entity_id": "usr-known", "geo_lat": 12.97, "geo_lon": 77.59,
        "timestamp": f"2026-01-0{i}T10:00:00", "resource_accessed": "/api/x",
        "source_ip": "1.2.3.4", "device_fingerprint": "fp1",
        "session_duration_min": 5.0,
    } for i in range(1, 6)])
    baselines = build_entity_baselines(train)
    assert baselines["usr-known"]["n_history_sessions"] == 5

    session = pd.DataFrame([{
        "session_id": "s1", "entity_id": "usr-known", "entity_type": "user",
        "resource_accessed": "/api/x", "auth_method": "password",
        "source_ip": "1.2.3.4", "device_fingerprint": "fp1", "geo_lat": 12.97,
        "geo_lon": 77.59, "session_duration_min": 5.0, "auth_success": True,
        "timestamp": "2026-01-10T10:00:00", "command_sequence_str": "",
        "label": "normal", "anomaly_type": None,
    }])
    feats = compute_features(session, baselines)
    assert feats.iloc[0]["is_cold_start"] == 0
    assert feats.iloc[0]["geo_distance_km"] == 0
