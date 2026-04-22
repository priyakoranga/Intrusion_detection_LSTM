"""
Inference engine — loads trained models and classifies packets.
Used by both the live simulator and the Streamlit dashboard.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.preprocessor import TrafficPreprocessor
from models.models import RFModel, XGBModel, IFModel, LSTMModel, EnsembleModel
from utils.threat_intel import (
    should_block, block_ip, log_alert,
    compute_risk_score, is_blocked
)

LABEL_MAP = {0: "Normal", 1: "Suspicious", 2: "Malicious"}
THRESHOLD = 0.80   # confidence threshold for auto-blocking


class IDSEngine:
    def __init__(self):
        self.preprocessor = None
        self.rf            = None
        self.xgb           = None
        self.if_model      = None
        self.lstm          = None
        self.ensemble      = None
        self.loaded        = False

    def load(self):
        """Load all saved models. Trains new ones if not found."""
        print("[IDS Engine] Loading models...")
        try:
            self.preprocessor = TrafficPreprocessor.load("models/preprocessor.pkl")
        except Exception:
            print("[IDS Engine] No preprocessor found — running training...")
            from train import train
            train()
            self.preprocessor = TrafficPreprocessor.load("models/preprocessor.pkl")

        self.rf = RFModel()
        self.rf.load()

        self.xgb = XGBModel()
        self.xgb.load()

        self.if_model = IFModel()
        self.if_model.load()

        # LSTM optional
        try:
            self.lstm = LSTMModel(input_dim=26)
            self.lstm.load()
        except Exception:
            self.lstm = None

        self.ensemble = EnsembleModel(self.rf, self.xgb, self.lstm)
        self.loaded   = True
        print("[IDS Engine] All models loaded.")

    def classify_packet(self, packet: dict) -> dict:
        """Classify a single packet dict. Returns full result."""
        if not self.loaded:
            self.load()

        src_ip = packet.get("src_ip", "0.0.0.0")

        # Already blocked?
        if is_blocked(src_ip):
            return {
                "label": 2, "label_name": "Malicious",
                "confidence": 1.0, "risk_score": 100.0,
                "blocked": True, "src_ip": src_ip,
                "attack_type": "Blocked IP",
                "model_votes": {},
            }

        # Preprocess
        X = self.preprocessor.transform_single(packet)

        # Individual model votes
        rf_pred  = int(self.rf.predict(X)[0])
        xgb_pred = int(self.xgb.predict(X)[0])
        if_pred  = int(self.if_model.predict(X)[0])

        # Ensemble prediction with confidence
        preds, confs, proba = self.ensemble.predict_with_confidence(X)
        label      = int(preds[0])
        confidence = float(confs[0])

        # Anomaly score from Isolation Forest
        anomaly_score = float(self.if_model.anomaly_score(X)[0])

        # Risk score
        risk_score = compute_risk_score(label, confidence)

        # Auto-block if malicious and high confidence
        auto_blocked = False
        if should_block(label, confidence, THRESHOLD):
            block_ip(src_ip, f"Auto-blocked: {LABEL_MAP[label]} ({confidence:.0%})")
            auto_blocked = True

        # Log alert if not normal
        if label > 0:
            log_alert(
                src_ip=src_ip,
                label=LABEL_MAP[label],
                confidence=confidence,
                attack_type=packet.get("attack_type", "Unknown"),
            )

        return {
            "label":         label,
            "label_name":    LABEL_MAP[label],
            "confidence":    confidence,
            "risk_score":    risk_score,
            "anomaly_score": anomaly_score,
            "blocked":       auto_blocked,
            "src_ip":        src_ip,
            "dst_ip":        packet.get("dst_ip", "?"),
            "src_port":      packet.get("src_port", 0),
            "dst_port":      packet.get("dst_port", 0),
            "attack_type":   packet.get("attack_type", "Unknown"),
            "timestamp":     packet.get("timestamp", ""),
            "proba":         proba[0].tolist(),
            "model_votes": {
                "Random Forest":     LABEL_MAP[rf_pred],
                "XGBoost":           LABEL_MAP[xgb_pred],
                "Isolation Forest":  LABEL_MAP[if_pred],
            },
        }

    def classify_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Classify an entire DataFrame of traffic."""
        if not self.loaded:
            self.load()
        X          = self.preprocessor.transform(df)
        preds, confs, proba = self.ensemble.predict_with_confidence(X)
        df = df.copy()
        df["predicted_label"]      = preds
        df["predicted_label_name"] = [LABEL_MAP[p] for p in preds]
        df["confidence"]           = confs
        df["risk_score"]           = [
            compute_risk_score(p, c)
            for p, c in zip(preds, confs)
        ]
        return df


# Singleton engine
_engine = IDSEngine()

def get_engine() -> IDSEngine:
    if not _engine.loaded:
        _engine.load()
    return _engine
