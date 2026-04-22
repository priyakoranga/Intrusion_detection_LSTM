"""
Synthetic network traffic generator.
Produces realistic normal, suspicious, and malicious traffic samples.
Used when real datasets (CICIDS2017 / UNSW-NB15) are not available.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

FEATURE_COLS = [
    "duration", "protocol_type", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised",
    "count", "srv_count", "serror_rate", "rerror_rate",
    "same_srv_rate", "diff_srv_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_serror_rate",
    "dst_host_rerror_rate", "src_port", "dst_port", "packet_size"
]

LABEL_MAP   = {0: "Normal", 1: "Suspicious", 2: "Malicious"}
ATTACK_TYPES = ["DoS", "Probe", "R2L", "U2R", "Normal"]


def _rand(lo, hi, size=1, dtype=float):
    if dtype == int:
        return np.random.randint(lo, hi + 1, size)
    return np.random.uniform(lo, hi, size)


def generate_normal(n: int) -> pd.DataFrame:
    rows = {
        "duration":                _rand(0, 100, n),
        "protocol_type":           np.random.choice([0, 1, 2], n),
        "src_bytes":               _rand(0, 50_000, n),
        "dst_bytes":               _rand(0, 50_000, n),
        "land":                    np.zeros(n),
        "wrong_fragment":          np.zeros(n),
        "urgent":                  np.zeros(n),
        "hot":                     _rand(0, 5, n),
        "num_failed_logins":       np.zeros(n),
        "logged_in":               np.ones(n),
        "num_compromised":         np.zeros(n),
        "count":                   _rand(1, 50, n),
        "srv_count":               _rand(1, 50, n),
        "serror_rate":             _rand(0, 0.1, n),
        "rerror_rate":             _rand(0, 0.1, n),
        "same_srv_rate":           _rand(0.7, 1.0, n),
        "diff_srv_rate":           _rand(0, 0.3, n),
        "dst_host_count":          _rand(100, 255, n),
        "dst_host_srv_count":      _rand(100, 255, n),
        "dst_host_same_srv_rate":  _rand(0.7, 1.0, n),
        "dst_host_diff_srv_rate":  _rand(0, 0.3, n),
        "dst_host_serror_rate":    _rand(0, 0.1, n),
        "dst_host_rerror_rate":    _rand(0, 0.1, n),
        "src_port":                _rand(1024, 65535, n),
        "dst_port":                np.random.choice([80, 443, 22, 53, 8080], n),
        "packet_size":             _rand(64, 1500, n),
        "label":                   np.zeros(n, dtype=int),
        "attack_type":             ["Normal"] * n,
    }
    return pd.DataFrame(rows)


def generate_suspicious(n: int) -> pd.DataFrame:
    rows = {
        "duration":                _rand(0, 300, n),
        "protocol_type":           np.random.choice([0, 1, 2], n),
        "src_bytes":               _rand(0, 200_000, n),
        "dst_bytes":               _rand(0, 10_000, n),
        "land":                    np.random.choice([0, 1], n, p=[0.8, 0.2]),
        "wrong_fragment":          _rand(0, 3, n),
        "urgent":                  np.random.choice([0, 1], n, p=[0.7, 0.3]),
        "hot":                     _rand(5, 20, n),
        "num_failed_logins":       _rand(1, 5, n),
        "logged_in":               np.random.choice([0, 1], n),
        "num_compromised":         _rand(0, 5, n),
        "count":                   _rand(100, 255, n),
        "srv_count":               _rand(50, 200, n),
        "serror_rate":             _rand(0.3, 0.7, n),
        "rerror_rate":             _rand(0.2, 0.6, n),
        "same_srv_rate":           _rand(0.3, 0.7, n),
        "diff_srv_rate":           _rand(0.3, 0.7, n),
        "dst_host_count":          _rand(50, 255, n),
        "dst_host_srv_count":      _rand(10, 100, n),
        "dst_host_same_srv_rate":  _rand(0.3, 0.7, n),
        "dst_host_diff_srv_rate":  _rand(0.3, 0.7, n),
        "dst_host_serror_rate":    _rand(0.3, 0.7, n),
        "dst_host_rerror_rate":    _rand(0.2, 0.5, n),
        "src_port":                _rand(1, 1024, n),
        "dst_port":                np.random.choice([22, 23, 3389, 445], n),
        "packet_size":             _rand(64, 3000, n),
        "label":                   np.ones(n, dtype=int),
        "attack_type":             np.random.choice(["Probe", "R2L"], n),
    }
    return pd.DataFrame(rows)


def generate_malicious(n: int) -> pd.DataFrame:
    rows = {
        "duration":                _rand(0, 10, n),
        "protocol_type":           np.random.choice([0, 1], n),
        "src_bytes":               _rand(0, 1_000_000, n),
        "dst_bytes":               np.zeros(n),
        "land":                    np.ones(n),
        "wrong_fragment":          _rand(3, 10, n),
        "urgent":                  np.ones(n),
        "hot":                     _rand(20, 100, n),
        "num_failed_logins":       _rand(5, 20, n),
        "logged_in":               np.zeros(n),
        "num_compromised":         _rand(5, 50, n),
        "count":                   np.full(n, 255),
        "srv_count":               np.full(n, 255),
        "serror_rate":             _rand(0.8, 1.0, n),
        "rerror_rate":             _rand(0.8, 1.0, n),
        "same_srv_rate":           _rand(0, 0.2, n),
        "diff_srv_rate":           _rand(0.8, 1.0, n),
        "dst_host_count":          np.full(n, 255),
        "dst_host_srv_count":      np.full(n, 255),
        "dst_host_same_srv_rate":  _rand(0, 0.2, n),
        "dst_host_diff_srv_rate":  _rand(0.8, 1.0, n),
        "dst_host_serror_rate":    _rand(0.8, 1.0, n),
        "dst_host_rerror_rate":    _rand(0.8, 1.0, n),
        "src_port":                _rand(1, 100, n),
        "dst_port":                np.random.choice([80, 443, 22, 3306, 6379], n),
        "packet_size":             _rand(1500, 65535, n),
        "label":                   np.full(n, 2, dtype=int),
        "attack_type":             np.random.choice(["DoS", "U2R"], n),
    }
    return pd.DataFrame(rows)


def generate_dataset(n_normal=5000, n_suspicious=2000, n_malicious=1000) -> pd.DataFrame:
    df = pd.concat([
        generate_normal(n_normal),
        generate_suspicious(n_suspicious),
        generate_malicious(n_malicious),
    ], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add realistic timestamps
    base_time = datetime.now() - timedelta(hours=24)
    df["timestamp"] = [
        (base_time + timedelta(seconds=i * 10)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(len(df))
    ]
    # Add fake IPs
    df["src_ip"] = [f"192.168.{random.randint(0,255)}.{random.randint(1,254)}" for _ in range(len(df))]
    df["dst_ip"] = [f"10.0.{random.randint(0,10)}.{random.randint(1,50)}" for _ in range(len(df))]
    return df


def generate_live_packet() -> dict:
    """Generate a single fake packet for live simulation."""
    roll = random.random()
    if roll < 0.75:
        row = generate_normal(1)
    elif roll < 0.92:
        row = generate_suspicious(1)
    else:
        row = generate_malicious(1)

    pkt = row.iloc[0].to_dict()
    pkt["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pkt["src_ip"]    = f"192.168.{random.randint(0,255)}.{random.randint(1,254)}"
    pkt["dst_ip"]    = f"10.0.{random.randint(0,5)}.{random.randint(1,20)}"
    return pkt


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/network_traffic.csv", index=False)
    print(f"Generated {len(df)} samples")
    print(df["label"].value_counts())
