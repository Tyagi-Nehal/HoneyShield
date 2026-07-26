"""Per-entity deviation features, with a cold-start path for unseen entities."""

import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

from ..data_gen.entities import HONEYTOKEN_RESOURCE


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))


def compute_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """Windowed burst/rate features computed over entity and IP history."""
    df = df.sort_values("timestamp").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["failed_auth_5min"] = 0
    for entity_id, g in df.groupby("entity_id"):
        idx = g.index
        ts = g["timestamp"].values
        failed = (~g["auth_success"].astype(bool)).values.astype(int)
        counts = np.zeros(len(g), dtype=int)
        window_start = 0
        running = 0
        for i in range(len(g)):
            while ts[i] - ts[window_start] > np.timedelta64(5, "m"):
                running -= failed[window_start]
                window_start += 1
            running += failed[i]
            counts[i] = running
        df.loc[idx, "failed_auth_5min"] = counts

    df["distinct_entities_from_ip_1hr"] = 1
    for ip, g in df.groupby("source_ip"):
        idx = g.index
        ts = g["timestamp"].values
        ents = g["entity_id"].values
        result = np.zeros(len(g), dtype=int)
        window_start = 0
        for i in range(len(g)):
            while ts[i] - ts[window_start] > np.timedelta64(1, "h"):
                window_start += 1
            result[i] = len(set(ents[window_start:i + 1]))
        df.loc[idx, "distinct_entities_from_ip_1hr"] = result

    df["distinct_resources_1hr"] = 1
    for entity_id, g in df.groupby("entity_id"):
        idx = g.index
        ts = g["timestamp"].values
        res = g["resource_accessed"].values
        result = np.zeros(len(g), dtype=int)
        window_start = 0
        for i in range(len(g)):
            while ts[i] - ts[window_start] > np.timedelta64(1, "h"):
                window_start += 1
            result[i] = len(set(res[window_start:i + 1]))
        df.loc[idx, "distinct_resources_1hr"] = result

    return df[["session_id", "failed_auth_5min", "distinct_entities_from_ip_1hr",
               "distinct_resources_1hr"]]


def build_entity_baselines(train_df: pd.DataFrame) -> dict:
    """Compute per-entity baseline stats from a training window only."""
    baselines = {}
    for entity_id, g in train_df.groupby("entity_id"):
        hours = pd.to_datetime(g["timestamp"]).dt.hour
        baselines[entity_id] = {
            "home_lat": g["geo_lat"].median(),
            "home_lon": g["geo_lon"].median(),
            "typical_hour_mean": hours.mean(),
            "typical_hour_std": max(hours.std(), 1.0) if len(g) > 1 else 3.0,
            "usual_resources": set(g["resource_accessed"].unique()),
            "usual_ips": set(g["source_ip"].unique()),
            "usual_fingerprint": g["device_fingerprint"].mode().iloc[0] if len(g) else None,
            "duration_mean": g["session_duration_min"].mean(),
            "duration_std": max(g["session_duration_min"].std(), 0.5) if len(g) > 1 else 2.0,
            "n_history_sessions": len(g),
            "resource_diversity": g["resource_accessed"].nunique(),
            "usual_gateway": g["gateway_ip"].mode().iloc[0] if "gateway_ip" in g and len(g) else None,
            "rtt_mean": g["rtt_ms"].mean() if "rtt_ms" in g else 20.0,
            "rtt_std": max(g["rtt_ms"].std(), 2.0) if "rtt_ms" in g and len(g) > 1 else 10.0,
        }
    return baselines


POP_DEFAULT = {
    "typical_hour_mean": 13.0, "typical_hour_std": 6.0,
    "duration_mean": 10.0, "duration_std": 8.0,
}


def compute_features(df: pd.DataFrame, baselines: dict) -> pd.DataFrame:
    """Compute deviation features for every session against its entity's
    baseline (or population defaults for cold-start entities)."""
    seq_feats = compute_sequence_features(df).set_index("session_id")

    rows = []
    for _, r in df.iterrows():
        b = baselines.get(r["entity_id"])
        is_cold_start = b is None or b["n_history_sessions"] < 3

        hour = pd.to_datetime(r["timestamp"]).hour
        if b is not None:
            hour_dev = abs(hour - b["typical_hour_mean"]) / b["typical_hour_std"]
            geo_dist_km = haversine_km(r["geo_lat"], r["geo_lon"], b["home_lat"], b["home_lon"])
            new_resource = int(r["resource_accessed"] not in b["usual_resources"])
            new_ip = int(r["source_ip"] not in b["usual_ips"])
            fp_mismatch = int(r["device_fingerprint"] != b["usual_fingerprint"])
            duration_z = abs(r["session_duration_min"] - b["duration_mean"]) / b["duration_std"]
            resource_diversity_baseline = b["resource_diversity"]
            gateway_mismatch = int(r.get("gateway_ip") != b.get("usual_gateway"))
            rtt_dev = min(6.0, abs(r.get("rtt_ms", b["rtt_mean"]) - b["rtt_mean"]) / b["rtt_std"])
        else:
            hour_dev = abs(hour - POP_DEFAULT["typical_hour_mean"]) / POP_DEFAULT["typical_hour_std"]
            geo_dist_km = 0.0
            new_resource, new_ip, fp_mismatch = 1, 1, 0
            duration_z = abs(r["session_duration_min"] - POP_DEFAULT["duration_mean"]) / POP_DEFAULT["duration_std"]
            resource_diversity_baseline = 0
            gateway_mismatch = 1
            rtt_dev = 0.0

        cmds = str(r.get("command_sequence_str", "") or "")
        n_cmds = len(cmds.split("|")) if cmds else 0
        has_privileged_cmd = int(any(c in cmds for c in
                                      ["grant_privilege", "revoke_privilege", "delete", "config_change"]))

        seq = seq_feats.loc[r["session_id"]] if r["session_id"] in seq_feats.index else \
            pd.Series({"failed_auth_5min": 0, "distinct_entities_from_ip_1hr": 1,
                       "distinct_resources_1hr": 1})

        rows.append({
            "session_id": r["session_id"],
            "entity_id": r["entity_id"],
            "entity_type": r["entity_type"],
            "auth_method": r["auth_method"],
            "auth_failed": int(not r["auth_success"]),
            "hour_deviation": round(hour_dev, 3),
            "geo_distance_km": round(geo_dist_km, 2),
            "is_new_resource": new_resource,
            "is_new_source_ip": new_ip,
            "is_fingerprint_mismatch": fp_mismatch,
            "duration_zscore": round(duration_z, 3),
            "n_commands": n_cmds,
            "has_privileged_command": has_privileged_cmd,
            "baseline_resource_diversity": resource_diversity_baseline,
            "is_cold_start": int(is_cold_start),
            "failed_auth_5min": int(seq["failed_auth_5min"]),
            "distinct_entities_from_ip_1hr": int(seq["distinct_entities_from_ip_1hr"]),
            "distinct_resources_1hr": int(seq["distinct_resources_1hr"]),
            "gateway_mismatch": gateway_mismatch,
            "accessed_honeytoken": int(r["resource_accessed"] == HONEYTOKEN_RESOURCE),
            "rtt_deviation": round(rtt_dev, 3),
            "label": r.get("label", None),
            "anomaly_type": r.get("anomaly_type", None),
        })
    return pd.DataFrame(rows)
