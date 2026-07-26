import sys
sys.path.insert(0, ".")

from src.data_gen.entities import generate_entity_population
from src.data_gen.attack_patterns import brute_force, impossible_travel, device_spoofing
from datetime import datetime


def test_entity_population_size_and_fields():
    entities = generate_entity_population(n_entities=50, seed=1, n_days=30)
    assert len(entities) == 50
    for e in entities:
        assert e.entity_type in ("user", "service_account", "edge_device")
        assert 0 <= e.onboarding_day < 30
        assert e.typical_hours[0] <= e.typical_hours[1] or e.typical_hours == (0, 24)


def test_late_onboarding_entities_exist():
    entities = generate_entity_population(n_entities=200, seed=1, n_days=30, late_onboard_frac=0.1)
    late = [e for e in entities if e.onboarding_day > 0]
    assert len(late) > 0, "expected some late-onboarding entities for cold-start testing"


def test_brute_force_produces_mostly_failed_auth():
    entities = generate_entity_population(n_entities=10, seed=2, n_days=10)
    rows = brute_force(entities[0], datetime(2026, 1, 1), n_attempts=10)
    assert len(rows) == 10
    assert all(r["anomaly_type"] == "brute_force" for r in rows)
    assert sum(1 for r in rows if not r["auth_success"]) >= 6, \
        "brute force should be mostly failed attempts"
    # all from a single attacker IP
    assert len({r["source_ip"] for r in rows}) == 1


def test_impossible_travel_two_distant_locations():
    entities = generate_entity_population(n_entities=10, seed=3, n_days=10)
    rows = impossible_travel(entities[0], datetime(2026, 1, 1))
    assert len(rows) == 2
    assert rows[0]["geo_city"] != rows[1]["geo_city"]


def test_device_spoofing_fingerprint_differs_from_entity():
    entities = generate_entity_population(n_entities=10, seed=4, n_days=10)
    entity = entities[0]
    rows = device_spoofing(entity, datetime(2026, 1, 1))
    assert rows[0]["device_fingerprint"] != entity.device_fingerprint
