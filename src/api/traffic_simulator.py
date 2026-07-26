"""Continuously generates synthetic sessions and posts them to the
real-time scoring API, printing each decision live. Mirrors the author's
Campus Fortress client_agent.py (a polling loop hitting a live endpoint),
extended here to occasionally inject an attack burst so the detection
layer's real-time response is visible while it runs.

Run the API first: uvicorn src.api.realtime_score:app --reload
Then:              python -m src.api.traffic_simulator
"""

import random
import time

import requests

URL = "http://127.0.0.1:8000/api/v1/score"

NORMAL_ENTITIES = ["usr-alice", "usr-bob", "usr-carol", "svc-billing", "dev-sensor01"]
RESOURCES = ["/api/orders", "/api/inventory", "/db/read", "/file/download"]
FINGERPRINTS = ["Windows-11|HTTPS|aa:bb:cc:dd:ee:01", "Ubuntu-22.04|SSH|11:22:33:44:55:66"]


def normal_event():
    return {
        "entity_id": random.choice(NORMAL_ENTITIES),
        "entity_type": "user",
        "source_ip": f"10.0.0.{random.randint(1, 50)}",
        "geo_lat": 12.97, "geo_lon": 77.59,
        "resource_accessed": random.choice(RESOURCES),
        "auth_success": True,
        "session_duration_min": round(random.uniform(1, 10), 1),
        "device_fingerprint": random.choice(FINGERPRINTS),
        "command_sequence": [],
    }


def brute_force_burst_event():
    return {
        "entity_id": "usr-targetacct",
        "entity_type": "user",
        "source_ip": "203.0.113.77",
        "geo_lat": 40.71, "geo_lon": -74.00,
        "resource_accessed": "/db/write",
        "auth_success": False,
        "session_duration_min": 0.1,
        "device_fingerprint": "Ubuntu-22.04|RDP|de:ad:be:ef:00:99",
        "command_sequence": [],
    }


def honeytoken_event():
    return {
        "entity_id": "usr-compromised",
        "entity_type": "user",
        "source_ip": "198.51.100.23",
        "geo_lat": 12.97, "geo_lon": 77.59,
        "resource_accessed": "/api/admin/backup_keys_2019",
        "auth_success": True,
        "session_duration_min": 2.0,
        "device_fingerprint": "Windows-11|HTTPS|aa:bb:cc:dd:ee:99",
        "command_sequence": [],
    }


if __name__ == "__main__":
    print(f"Streaming synthetic sessions to {URL} (Ctrl+C to stop)\n")
    tick = 0
    while True:
        tick += 1
        # inject a brute-force burst every 8th tick, a honeytoken touch
        # every 13th, to show live detection of both mechanisms
        if tick % 13 == 0:
            event = honeytoken_event()
        elif tick % 8 == 0:
            event = brute_force_burst_event()
        else:
            event = normal_event()
        try:
            res = requests.post(URL, json=event, timeout=5)
            r = res.json()
            print(f"[{r['entity_id']:16s}] risk={r['risk_score']:.3f}  "
                  f"type={r['predicted_type']:20s}  action={r['action']}")
        except Exception as e:
            print("API not reachable:", e)
        time.sleep(2)
