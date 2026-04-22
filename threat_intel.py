"""
Threat intelligence layer:
  - IP reputation checks (AbuseIPDB / VirusTotal)
  - GeoIP lookup
  - Auto-blocking logic
  - Alert system
"""
import os
import json
import requests
from datetime import datetime
from collections import defaultdict

ABUSEIPDB_KEY  = os.getenv("ABUSEIPDB_API_KEY", "")
VIRUSTOTAL_KEY = os.getenv("VIRUSTOTAL_API_KEY", "")
IPAPI_URL      = "http://ip-api.com/json/"   # free, no key needed


# ── Blocked IPs store (in-memory + file) ─────────────────────────────────────
BLOCKED_FILE = "data/blocked_ips.json"

def _load_blocked() -> dict:
    try:
        with open(BLOCKED_FILE) as f:
            return json.load(f)
    except Exception:
        return {}

def _save_blocked(blocked: dict):
    os.makedirs("data", exist_ok=True)
    with open(BLOCKED_FILE, "w") as f:
        json.dump(blocked, f, indent=2)

blocked_ips: dict = _load_blocked()


# ── Alert log ─────────────────────────────────────────────────────────────────
ALERT_FILE = "data/alerts.json"

def _load_alerts() -> list:
    try:
        with open(ALERT_FILE) as f:
            return json.load(f)
    except Exception:
        return []

def log_alert(src_ip: str, label: str, confidence: float, attack_type: str = "Unknown"):
    alerts = _load_alerts()
    alerts.append({
        "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "src_ip":      src_ip,
        "label":       label,
        "confidence":  round(float(confidence), 4),
        "attack_type": attack_type,
    })
    # Keep last 500 alerts
    alerts = alerts[-500:]
    os.makedirs("data", exist_ok=True)
    with open(ALERT_FILE, "w") as f:
        json.dump(alerts, f, indent=2)
    return alerts[-1]

def get_alerts(n: int = 50) -> list:
    return _load_alerts()[-n:]


# ── IP Reputation ─────────────────────────────────────────────────────────────
def check_abuseipdb(ip: str) -> dict:
    """Check IP reputation via AbuseIPDB (free 1000 req/day)."""
    if not ABUSEIPDB_KEY or ip.startswith(("192.168", "10.", "172.")):
        return {"score": 0, "source": "skipped (private IP)"}
    try:
        resp = requests.get(
            "https://api.abuseipdb.com/api/v2/check",
            headers={"Key": ABUSEIPDB_KEY, "Accept": "application/json"},
            params={"ipAddress": ip, "maxAgeInDays": 90},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json().get("data", {})
            return {
                "score":       data.get("abuseConfidenceScore", 0),
                "country":     data.get("countryCode", "?"),
                "isp":         data.get("isp", "?"),
                "total_reports": data.get("totalReports", 0),
                "source":      "AbuseIPDB",
            }
    except Exception as e:
        return {"score": 0, "source": f"error: {e}"}
    return {"score": 0, "source": "no data"}


def check_virustotal(ip: str) -> dict:
    """Check IP via VirusTotal (free 4 req/min)."""
    if not VIRUSTOTAL_KEY or ip.startswith(("192.168", "10.", "172.")):
        return {"malicious": 0, "source": "skipped (private IP)"}
    try:
        resp = requests.get(
            f"https://www.virustotal.com/api/v3/ip_addresses/{ip}",
            headers={"x-apikey": VIRUSTOTAL_KEY},
            timeout=5,
        )
        if resp.status_code == 200:
            stats = resp.json()["data"]["attributes"]["last_analysis_stats"]
            return {
                "malicious":  stats.get("malicious", 0),
                "suspicious": stats.get("suspicious", 0),
                "harmless":   stats.get("harmless", 0),
                "source":     "VirusTotal",
            }
    except Exception as e:
        return {"malicious": 0, "source": f"error: {e}"}
    return {"malicious": 0, "source": "no data"}


def geoip_lookup(ip: str) -> dict:
    """Free GeoIP lookup — no API key needed."""
    if ip.startswith(("192.168", "10.", "172.", "127.")):
        return {"country": "Local", "city": "LAN", "lat": 0, "lon": 0}
    try:
        resp = requests.get(f"{IPAPI_URL}{ip}", timeout=5)
        if resp.status_code == 200:
            d = resp.json()
            return {
                "country": d.get("country", "?"),
                "city":    d.get("city", "?"),
                "isp":     d.get("isp", "?"),
                "lat":     d.get("lat", 0),
                "lon":     d.get("lon", 0),
            }
    except Exception:
        pass
    return {"country": "Unknown", "city": "?", "lat": 0, "lon": 0}


# ── Auto-blocking ─────────────────────────────────────────────────────────────
def should_block(label: int, confidence: float, block_threshold: float = 0.85) -> bool:
    return label == 2 and confidence >= block_threshold

def block_ip(ip: str, reason: str = "Auto-blocked by IDS"):
    blocked_ips[ip] = {
        "blocked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
    }
    _save_blocked(blocked_ips)
    print(f"[IDS] BLOCKED: {ip} — {reason}")

def unblock_ip(ip: str):
    if ip in blocked_ips:
        del blocked_ips[ip]
        _save_blocked(blocked_ips)
        print(f"[IDS] UNBLOCKED: {ip}")

def is_blocked(ip: str) -> bool:
    return ip in blocked_ips

def get_blocked_list() -> dict:
    return _load_blocked()


# ── Risk score ────────────────────────────────────────────────────────────────
def compute_risk_score(label: int, confidence: float, abuse_score: int = 0) -> float:
    """0–100 risk score combining model confidence and threat intel."""
    base = {0: 0, 1: 40, 2: 80}.get(label, 0)
    model_contrib = base + (confidence * 15)
    intel_contrib = min(abuse_score * 0.2, 20)
    return min(round(model_contrib + intel_contrib, 1), 100.0)
