"""Builds the entity population, simulates normal sessions, and injects
attacks at controlled rates. Ground-truth labels are kept in a separate
column that can be dropped to produce an unlabeled inference view."""

import random
import argparse
from datetime import datetime, timedelta

import pandas as pd

from .entities import generate_entity_population
from .normal_behavior import generate_normal_session
from .attack_patterns import (
    brute_force, impossible_travel, credential_stuffing,
    lateral_movement, device_spoofing, low_and_slow_exfiltration,
    insider_drift,
)


def generate_dataset(
    n_entities: int = 250,
    n_days: int = 30,
    sessions_per_entity_per_day: float = 3.0,
    anomaly_rate: float = 0.02,
    seed: int = 42,
    start_date: str = "2026-06-25",
):
    random.seed(seed)
    entities = generate_entity_population(n_entities=n_entities, seed=seed, n_days=n_days)
    entity_by_id = {e.entity_id: e for e in entities}
    base_start = datetime.fromisoformat(start_date)

    normal_rows = []
    for e in entities:
        for d in range(n_days):
            if d < e.onboarding_day:
                continue
            day = base_start + timedelta(days=d)
            n_sessions = max(0, int(random.gauss(sessions_per_entity_per_day,
                                                   sessions_per_entity_per_day * 0.3)))
            for _ in range(n_sessions):
                normal_rows.append(generate_normal_session(e, day))

    total_normal = len(normal_rows)
    target_total = total_normal / (1 - anomaly_rate)
    n_anomaly_sessions_target = int(target_total * anomaly_rate)

    anomaly_rows = []
    pattern_names = list(brute_force.__module__ and [
        "brute_force", "impossible_travel", "credential_stuffing",
        "lateral_movement", "device_spoofing", "low_and_slow_exfiltration",
        "insider_drift",
    ])
    weights = [0.15, 0.20, 0.06, 0.15, 0.24, 0.12, 0.08]

    while len(anomaly_rows) < n_anomaly_sessions_target:
        pattern = random.choices(pattern_names, weights=weights, k=1)[0]
        day = base_start + timedelta(days=random.randint(0, n_days - 1))

        if pattern == "credential_stuffing":
            new_rows = credential_stuffing(entities, day)
        else:
            entity = random.choice(entities)
            fn = {
                "brute_force": brute_force,
                "impossible_travel": impossible_travel,
                "lateral_movement": lateral_movement,
                "device_spoofing": device_spoofing,
                "low_and_slow_exfiltration": low_and_slow_exfiltration,
                "insider_drift": insider_drift,
            }[pattern]
            new_rows = fn(entity, day)

        anomaly_rows.extend(new_rows)

    all_rows = normal_rows + anomaly_rows
    random.shuffle(all_rows)
    df = pd.DataFrame(all_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["command_sequence_str"] = df["command_sequence"].apply(
        lambda x: "|".join(x) if isinstance(x, list) and x else "")

    return df, entities


def split_train_inference(df: pd.DataFrame):
    """Labeled training view + label-hidden inference view."""
    train_df = df.copy()
    inference_df = df.drop(columns=["label", "anomaly_type"]).copy()
    return train_df, inference_df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic access-log dataset")
    parser.add_argument("--n_entities", type=int, default=250)
    parser.add_argument("--n_days", type=int, default=30)
    parser.add_argument("--anomaly_rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()

    df, entities = generate_dataset(
        n_entities=args.n_entities, n_days=args.n_days,
        anomaly_rate=args.anomaly_rate, seed=args.seed,
    )
    train_df, inference_df = split_train_inference(df)

    import os
    os.makedirs(args.out_dir, exist_ok=True)
    train_df.drop(columns=["command_sequence"]).to_csv(
        f"{args.out_dir}/access_log_labeled.csv", index=False)
    inference_df.drop(columns=["command_sequence"]).to_csv(
        f"{args.out_dir}/access_log_inference.csv", index=False)

    print(f"Total sessions: {len(df)}")
    print(f"Normal: {(df['label']=='normal').sum()}  "
          f"Anomaly: {(df['label']=='anomaly').sum()}  "
          f"({(df['label']=='anomaly').mean()*100:.2f}%)")
    print(df['anomaly_type'].value_counts(dropna=True))
    print(f"\nSaved to {args.out_dir}/access_log_labeled.csv and access_log_inference.csv")


if __name__ == "__main__":
    main()
