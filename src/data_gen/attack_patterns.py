"""Attack pattern injectors — one function per category in the taxonomy:
brute_force, impossible_travel, credential_stuffing, lateral_movement,
device_spoofing, low_and_slow_exfiltration, insider_drift."""

import random
import uuid
from datetime import timedelta

from faker import Faker

from .entities import RESOURCE_POOL, GEO_HUBS, HONEYTOKEN_RESOURCE
from .normal_behavior import _jitter_geo

fake = Faker()


def _base_row(entity, ts, off_network=True, **overrides):
    """off_network=True (default) simulates attacker infrastructure: a
    foreign gateway and an RTT well outside the entity's trusted-network
    baseline (either suspiciously low, suggesting a local relay/proxy, or
    high, suggesting a distant/tunneled connection) -- mirrors Campus
    Fortress's Tier-1 network fingerprinting check. Insider-originated
    patterns (insider_drift, low_and_slow_exfiltration) pass
    off_network=False since they genuinely originate from the trusted
    network -- network fingerprinting alone cannot catch those, which is
    an intentional and realistic gap this feature does not paper over.
    """
    if off_network:
        gateway_ip = fake.ipv4_private()
        rtt_lo, rtt_hi = entity.typical_rtt_ms
        rtt_ms = round(random.choice([
            random.uniform(0.5, max(1, rtt_lo - 3)),      # suspiciously fast, local relay
            random.uniform(rtt_hi + 60, rtt_hi + 220),      # suspiciously slow, distant/tunneled
        ]), 1)
    else:
        gateway_ip = entity.home_gateway_ip
        rtt_lo, rtt_hi = entity.typical_rtt_ms
        rtt_ms = round(random.uniform(rtt_lo, rtt_hi), 1)

    row = {
        "session_id": str(uuid.uuid4()),
        "entity_id": entity.entity_id,
        "entity_type": entity.entity_type,
        "timestamp": ts.isoformat(),
        "source_ip": fake.ipv4_public(),
        "gateway_ip": gateway_ip,
        "rtt_ms": rtt_ms,
        "geo_city": entity.home_geo[0],
        "geo_lat": entity.home_geo[1],
        "geo_lon": entity.home_geo[2],
        "resource_accessed": random.choice(entity.usual_resources),
        "auth_method": entity.auth_method,
        "auth_success": True,
        "session_duration_min": round(random.uniform(0.2, 5.0), 2),
        "command_sequence": [],
        "device_fingerprint": entity.device_fingerprint,
        "label": "anomaly",
        "anomaly_type": None,
    }
    row.update(overrides)
    return row


def brute_force(entity, base_date, n_attempts=None):
    n_attempts = n_attempts or random.randint(8, 25)
    start = base_date.replace(
        hour=random.randint(0, 23), minute=random.randint(0, 59))
    attacker_ip = fake.ipv4_public()
    rows = []
    for i in range(n_attempts):
        ts = start + timedelta(seconds=i * random.uniform(1, 4))
        success = (i == n_attempts - 1) and random.random() < 0.3
        rows.append(_base_row(
            entity, ts,
            source_ip=attacker_ip,
            auth_success=success,
            session_duration_min=round(random.uniform(0.05, 0.3), 2),
            anomaly_type="brute_force",
        ))
    return rows


def impossible_travel(entity, base_date):
    city_a = entity.home_geo
    city_b = random.choice([g for g in GEO_HUBS if g[0] != city_a[0]])
    t1 = base_date.replace(hour=random.randint(0, 20), minute=random.randint(0, 59))
    gap_minutes = random.randint(15, 90)  # too short to physically travel
    t2 = t1 + timedelta(minutes=gap_minutes)
    rows = [
        _base_row(entity, t1, off_network=False, geo_city=city_a[0], geo_lat=city_a[1], geo_lon=city_a[2],
                   anomaly_type="impossible_travel"),
        _base_row(entity, t2, geo_city=city_b[0], geo_lat=city_b[1], geo_lon=city_b[2],
                   source_ip=fake.ipv4_public(), anomaly_type="impossible_travel"),
    ]
    return rows


def credential_stuffing(entity_pool, base_date, n_entities=None):
    n_entities = n_entities or random.randint(15, 40)
    attacker_ips = [fake.ipv4_public() for _ in range(random.randint(1, 3))]
    targets = random.sample(entity_pool, k=min(n_entities, len(entity_pool)))
    start = base_date.replace(hour=random.randint(0, 23), minute=random.randint(0, 59))
    rows = []
    for i, entity in enumerate(targets):
        ts = start + timedelta(seconds=i * random.uniform(0.5, 3))
        success = random.random() < 0.05
        rows.append(_base_row(
            entity, ts,
            source_ip=random.choice(attacker_ips),
            auth_success=success,
            session_duration_min=round(random.uniform(0.05, 0.2), 2),
            anomaly_type="credential_stuffing",
        ))
    return rows


def lateral_movement(entity, base_date):
    start = base_date.replace(hour=random.randint(0, 23), minute=random.randint(0, 59))
    unusual_resources = [r for r in RESOURCE_POOL if r not in entity.usual_resources]
    touched = random.sample(unusual_resources, k=min(len(unusual_resources), random.randint(4, 8)))
    if random.random() < 0.3:
        touched.append(HONEYTOKEN_RESOURCE)  # broad probing sometimes hits the decoy
        random.shuffle(touched)
    rows = []
    for i, res in enumerate(touched):
        ts = start + timedelta(minutes=i * random.uniform(1, 5))
        rows.append(_base_row(
            entity, ts, off_network=False,
            resource_accessed=res,
            command_sequence=random.choices(
                ["list", "read", "export", "download_bulk", "grant_privilege"],
                k=random.randint(1, 3)),
            anomaly_type="lateral_movement",
        ))
    return rows


def device_spoofing(entity, base_date):
    ts = base_date.replace(hour=random.randint(0, 23), minute=random.randint(0, 59))
    spoofed_fp = fake.mac_address() + "|SPOOFED-OS|" + random.choice(["MQTT", "HTTPS"])
    return [_base_row(
        entity, ts, off_network=False,
        device_fingerprint=spoofed_fp,
        source_ip=fake.ipv4_public(),
        anomaly_type="device_spoofing",
    )]


def low_and_slow_exfiltration(entity, base_date, n_days=None):
    n_days = n_days or random.randint(7, 21)
    rows = []
    off_hour = random.choice([1, 2, 3, 4])
    for d in range(n_days):
        day = base_date + timedelta(days=d)
        ts = day.replace(hour=off_hour, minute=random.randint(0, 59))
        rows.append(_base_row(
            entity, ts, off_network=False,
            resource_accessed=random.choice(
                [r for r in RESOURCE_POOL if "file" in r or "db" in r] or RESOURCE_POOL),
            command_sequence=["read", "export"],
            session_duration_min=round(random.uniform(1.0, 4.0), 2),
            anomaly_type="low_and_slow_exfiltration",
        ))
    return rows


def insider_drift(entity, base_date, n_events=None):
    n_events = n_events or random.randint(5, 12)
    rows = []
    expanding_pool = [r for r in RESOURCE_POOL if r not in entity.usual_resources]
    for i in range(n_events):
        day = base_date + timedelta(days=i * random.randint(2, 5))
        start_h, end_h = entity.typical_hours
        hour = random.randint(int(start_h), int(min(end_h, 23)))
        ts = day.replace(hour=hour, minute=random.randint(0, 59))
        new_res = random.choice(expanding_pool) if expanding_pool else random.choice(RESOURCE_POOL)
        rows.append(_base_row(
            entity, ts, off_network=False,
            resource_accessed=new_res,
            command_sequence=["list", "read"],
            anomaly_type="insider_drift",
        ))
    return rows


ATTACK_REGISTRY = {
    "brute_force": brute_force,
    "impossible_travel": impossible_travel,
    "lateral_movement": lateral_movement,
    "device_spoofing": device_spoofing,
    "low_and_slow_exfiltration": low_and_slow_exfiltration,
    "insider_drift": insider_drift,
    # credential_stuffing needs entity_pool, handled separately
}
