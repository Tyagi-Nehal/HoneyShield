"""Generates a population of users, service accounts, and edge devices,
each with a stable baseline behavior pattern used to simulate normal
sessions and inject anomalies against."""

import random
from dataclasses import dataclass, field
from faker import Faker

fake = Faker()

ENTITY_TYPES = ["user", "service_account", "edge_device"]
ENTITY_TYPE_WEIGHTS = [0.65, 0.15, 0.20]

AUTH_METHODS = ["password", "token", "certificate", "biometric"]

RESOURCE_POOL = [
    "/api/orders", "/api/inventory", "/api/customers", "/api/payments",
    "/api/reports", "/api/admin/users", "/api/admin/config", "/api/auth/refresh",
    "/edge/telemetry", "/edge/firmware", "/edge/control", "/db/read",
    "/db/write", "/file/upload", "/file/download", "/vpn/gateway",
]

# Honeytoken: a decoy resource deliberately excluded from RESOURCE_POOL, so
# it never appears in any entity's usual_resources or gets sampled by
# normal session generation. No legitimate user has any reason to touch
# it -- any access is treated as a near-certain compromise indicator,
# independent of every other signal. Standard SOC canary-token practice.
HONEYTOKEN_RESOURCE = "/api/admin/backup_keys_2019"

COMMANDS_POOL = [
    "list", "read", "write", "update", "delete", "export", "config_change",
    "restart_service", "grant_privilege", "revoke_privilege", "download_bulk",
]

GEO_HUBS = [
    ("Bengaluru", 12.9716, 77.5946),
    ("Mumbai", 19.0760, 72.8777),
    ("Delhi", 28.7041, 77.1025),
    ("Chennai", 13.0827, 80.2707),
    ("Hyderabad", 17.3850, 78.4867),
    ("Singapore", 1.3521, 103.8198),
    ("Frankfurt", 50.1109, 8.6821),
    ("New York", 40.7128, -74.0060),
]


@dataclass
class EntityProfile:
    entity_id: str
    entity_type: str
    home_geo: tuple            # (city, lat, lon)
    typical_hours: tuple       # (start_hour, end_hour) in 24h local
    usual_resources: list      # subset of RESOURCE_POOL this entity normally touches
    auth_method: str
    device_fingerprint: str    # "OS/firmware + protocol" string, stable per entity
    privilege_level: str       # "standard" | "elevated" | "admin"
    typical_session_minutes: float
    active_days: list = field(default_factory=lambda: list(range(7)))  # 0=Mon
    onboarding_day: int = 0    # day index (from dataset start) entity first appears
    home_gateway_ip: str = ""  # trusted network gateway, Campus Fortress Tier-1 style
    typical_rtt_ms: tuple = (5, 40)  # (min, max) round-trip latency on the trusted network


def _make_fingerprint(entity_type: str) -> str:
    if entity_type == "edge_device":
        os_opts = ["FreeRTOS-10.4", "Embedded-Linux-5.10", "Zephyr-3.2"]
        proto = random.choice(["MQTT", "CoAP", "Modbus-TCP"])
    else:
        os_opts = ["Windows-11", "macOS-14", "Ubuntu-22.04", "Windows-10"]
        proto = random.choice(["HTTPS", "SSH", "RDP"])
    mac = fake.mac_address()
    return f"{random.choice(os_opts)}|{proto}|{mac}"


def generate_entity_population(n_entities: int = 250, seed: int = 42,
                                 n_days: int = 30, late_onboard_frac: float = 0.12) -> list:
    """~8% of entities are "late-onboarding" for a genuine cold-start test set."""
    random.seed(seed)
    Faker.seed(seed)

    entities = []
    for i in range(n_entities):
        etype = random.choices(ENTITY_TYPES, weights=ENTITY_TYPE_WEIGHTS, k=1)[0]

        if etype == "edge_device":
            entity_id = f"dev-{fake.hexify(text='^^^^^^^^')}"
            typical_hours = (0, 24)
            privilege = "standard"
            usual_resources = random.sample(
                [r for r in RESOURCE_POOL if r.startswith("/edge")] +
                random.sample(RESOURCE_POOL, 2), k=3)
            session_len = random.uniform(0.5, 3.0)
        elif etype == "service_account":
            entity_id = f"svc-{fake.user_name()}"
            typical_hours = (0, 24)
            privilege = random.choices(["standard", "elevated"], weights=[0.7, 0.3])[0]
            usual_resources = random.sample(RESOURCE_POOL, k=random.randint(3, 6))
            session_len = random.uniform(1.0, 15.0)
        else:
            entity_id = f"usr-{fake.user_name()}"
            start = random.choice([7, 8, 9])
            end = start + random.choice([8, 9, 10])
            typical_hours = (start, end)
            privilege = random.choices(
                ["standard", "elevated", "admin"], weights=[0.8, 0.15, 0.05])[0]
            usual_resources = random.sample(RESOURCE_POOL, k=random.randint(2, 5))
            session_len = random.uniform(5.0, 45.0)

        is_late = random.random() < late_onboard_frac
        onboarding_day = random.randint(int(n_days * 0.55), n_days - 1) if is_late else 0

        home_gateway_ip = fake.ipv4_private()
        # edge devices/service accounts sit on tighter, more stable network
        # paths than human users on varied wifi/mobile connections
        if etype in ("edge_device", "service_account"):
            typical_rtt_ms = (2, 15)
        else:
            typical_rtt_ms = (10, 60)

        entities.append(EntityProfile(
            entity_id=entity_id,
            entity_type=etype,
            home_geo=random.choice(GEO_HUBS),
            typical_hours=typical_hours,
            usual_resources=usual_resources,
            auth_method=random.choices(
                AUTH_METHODS, weights=[0.35, 0.30, 0.20, 0.15])[0],
            device_fingerprint=_make_fingerprint(etype),
            privilege_level=privilege,
            typical_session_minutes=session_len,
            onboarding_day=onboarding_day,
            home_gateway_ip=home_gateway_ip,
            typical_rtt_ms=typical_rtt_ms,
        ))
    return entities
