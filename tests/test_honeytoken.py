import sys
sys.path.insert(0, ".")

import pandas as pd
from src.data_gen.entities import RESOURCE_POOL, HONEYTOKEN_RESOURCE, generate_entity_population
from src.models.features import compute_features


def test_honeytoken_excluded_from_resource_pool():
    """No entity's usual_resources (sampled from RESOURCE_POOL) should ever
    be able to include the honeytoken -- it must be structurally impossible
    for a legitimate baseline to normalize access to it."""
    assert HONEYTOKEN_RESOURCE not in RESOURCE_POOL

    entities = generate_entity_population(n_entities=100, seed=5, n_days=30)
    for e in entities:
        assert HONEYTOKEN_RESOURCE not in e.usual_resources


def test_accessed_honeytoken_feature_flags_correctly():
    row_honeytoken = pd.DataFrame([{
        "session_id": "s1", "entity_id": "usr-x", "entity_type": "user",
        "resource_accessed": HONEYTOKEN_RESOURCE, "auth_method": "password",
        "source_ip": "1.2.3.4", "gateway_ip": "1.1.1.1", "rtt_ms": 20,
        "device_fingerprint": "fp1", "geo_lat": 12.9, "geo_lon": 77.6,
        "session_duration_min": 5.0, "auth_success": True,
        "timestamp": "2026-01-01T10:00:00", "command_sequence_str": "",
        "label": "anomaly", "anomaly_type": "lateral_movement",
    }])
    feats = compute_features(row_honeytoken, baselines={})
    assert feats.iloc[0]["accessed_honeytoken"] == 1

    row_normal = row_honeytoken.copy()
    row_normal.loc[0, "resource_accessed"] = "/api/orders"
    feats2 = compute_features(row_normal, baselines={})
    assert feats2.iloc[0]["accessed_honeytoken"] == 0
