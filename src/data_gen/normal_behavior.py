"""
Generates benign ("normal") sessions for an entity, sampled around its
habitual profile with realistic noise. This is the majority class and also
the reference distribution the baseline profiling model learns from.
"""

import random
import uuid
from datetime import datetime, timedelta

from faker import Faker

fake = Faker()


def _jitter_geo(home_geo, max_km=15):
    """Small random offset around home geo to simulate normal local movement."""
    city, lat, lon = home_geo
    dlat = random.uniform(-max_km / 111, max_km / 111)
    dlon = random.uniform(-max_km / 111, max_km / 111)
    return city, lat + dlat, lon + dlon


def _sample_timestamp(entity, base_date: datetime) -> datetime:
    start_h, end_h = entity.typical_hours
    if end_h > 24:
        end_h = 24
    hour = random.randint(int(start_h), max(int(start_h), int(end_h) - 1))
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    # small chance of a slightly-off-hours access (still "normal" noise)
    if random.random() < 0.05:
        hour = (hour + random.choice([-1, 1])) % 24
    return base_date.replace(hour=hour, minute=minute, second=second, microsecond=0)


def generate_normal_session(entity, base_date: datetime) -> dict:
    """Produce one benign session dict matching the access-log schema."""
    ts = _sample_timestamp(entity, base_date)
    city, lat, lon = _jitter_geo(entity.home_geo)
    resource = random.choice(entity.usual_resources)
    duration = max(0.2, random.gauss(entity.typical_session_minutes,
                                      entity.typical_session_minutes * 0.25))

    command_sequence = []
    if entity.privilege_level in ("elevated", "admin") or entity.entity_type == "service_account":
        n_cmds = random.randint(1, 4)
        command_sequence = random.choices(
            ["list", "read", "write", "update", "export"], k=n_cmds)
    else:
        if random.random() < 0.4:
            command_sequence = random.choices(["list", "read"], k=random.randint(1, 2))

    rtt_lo, rtt_hi = entity.typical_rtt_ms
    rtt_ms = round(max(1, random.gauss((rtt_lo + rtt_hi) / 2, (rtt_hi - rtt_lo) / 4)), 1)

    return {
        "session_id": str(uuid.uuid4()),
        "entity_id": entity.entity_id,
        "entity_type": entity.entity_type,
        "timestamp": ts.isoformat(),
        "source_ip": fake.ipv4_public(),
        "gateway_ip": entity.home_gateway_ip,
        "rtt_ms": rtt_ms,
        "geo_city": city,
        "geo_lat": round(lat, 4),
        "geo_lon": round(lon, 4),
        "resource_accessed": resource,
        "auth_method": entity.auth_method,
        "auth_success": True,
        "session_duration_min": round(duration, 2),
        "command_sequence": command_sequence,
        "device_fingerprint": entity.device_fingerprint,
        "label": "normal",
        "anomaly_type": None,
    }
