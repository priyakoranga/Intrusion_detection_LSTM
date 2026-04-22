"""
AI Models for Intrusion Detection:
  1. Random Forest Classifier
  2. XGBoost Classifier
  3. Isolation Forest (anomaly detection)
  4. LSTM Deep Learning model
  5. Ensemble (RF + XGB combined)
"""
import numpy as np
import pandas as pd
import joblib
import os
import json

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import xgboost as xgb

os.makedirs("models", exist_ok=True)
LABEL_MAP = {0: "Normal", 1: "Suspicious", 2: "Malicious"}


# ── 1. Random Forest ──────────────────────────────────────────────────────────
class RFModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.name = "Random Forest"

    def train(self, X_train, y_train):
        print(f"[{self.name}] Training...")
        self.model.fit(X_train, y_train)
        print(f"[{self.name}] Done.")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return self.model.feature_importances_

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return _eval_report(self.name, y_test, y_pred)

    def save(self, path="models/rf_model.pkl"):
        joblib.dump(self.model, path)

    def load(self, path="models/rf_model.pkl"):
        self.model = joblib.load(path)
        return self


# ── 2. XGBoost ────────────────────────────────────────────────────────────────
class XGBModel:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )
        self.name = "XGBoost"

    def train(self, X_train, y_train, X_val=None, y_val=None):
        print(f"[{self.name}] Training...")
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
        )
        print(f"[{self.name}] Done.")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return _eval_report(self.name, y_test, y_pred)

    def save(self, path="models/xgb_model.pkl"):
        joblib.dump(self.model, path)

    def load(self, path="models/xgb_model.pkl"):
        self.model = joblib.load(path)
        return self


# ── 3. Isolation Forest (anomaly detection) ──────────────────────────────────
class IFModel:
    def __init__(self, contamination: float = 0.15):
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.name = "Isolation Forest"

    def train(self, X_train, _y=None):
        print(f"[{self.name}] Training on unlabelled data...")
        self.model.fit(X_train)
        print(f"[{self.name}] Done.")

    def predict(self, X):
        """Returns 0=Normal, 2=Malicious (anomaly)."""
        raw = self.model.predict(X)
        return np.where(raw == 1, 0, 2)

    def anomaly_score(self, X):
        """Higher = more anomalous."""
        return -self.model.score_samples(X)

    def save(self, path="models/if_model.pkl"):
        joblib.dump(self.model, path)

    def load(self, path="models/if_model.pkl"):
        self.model = joblib.load(path)
        return self


# ── 4. LSTM Deep Learning ─────────────────────────────────────────────────────
class LSTMModel:
    def __init__(self, input_dim: int, num_classes: int = 3, seq_len: int = 10):
        self.input_dim   = input_dim
        self.num_classes = num_classes
        self.seq_len     = seq_len
        self.model       = None
        self.history     = None
        self.name        = "LSTM"
        self._build()

    def _build(self):
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import (
                LSTM, Dense, Dropout, BatchNormalization, Input
            )
            from tensorflow.keras.optimizers import Adam

            model = Sequential([
                Input(shape=(self.seq_len, self.input_dim)),
                LSTM(128, return_sequences=True),
                BatchNormalization(),
                Dropout(0.3),
                LSTM(64, return_sequences=False),
                BatchNormalization(),
                Dropout(0.3),
                Dense(64, activation="relu"),
                Dropout(0.2),
                Dense(self.num_classes, activation="softmax"),
            ])
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            self.model = model
            print(f"[{self.name}] Model built: {model.count_params():,} params")
        except ImportError:
            print("[LSTM] TensorFlow not installed — LSTM disabled.")
            self.model = None

    def _to_sequences(self, X):
        """Reshape flat features into (samples, seq_len, features)."""
        n = len(X)
        if n < self.seq_len:
            pad = np.zeros((self.seq_len - n, X.shape[1]))
            X   = np.vstack([pad, X])
            n   = self.seq_len
        seqs = np.array([X[i:i + self.seq_len] for i in range(n - self.seq_len + 1)])
        return seqs

    def train(self, X_train, y_train, epochs: int = 20, batch_size: int = 64):
        if self.model is None:
            return
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        X_seq = self._to_sequences(X_train)
        y_seq = y_train[self.seq_len - 1:]

        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3),
        ]
        print(f"[{self.name}] Training for up to {epochs} epochs...")
        self.history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=1,
        )

    def predict(self, X):
        if self.model is None:
            return np.zeros(len(X), dtype=int)
        X_seq = self._to_sequences(X)
        proba = self.model.predict(X_seq, verbose=0)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X):
        if self.model is None:
            n = len(X)
            return np.column_stack([np.ones(n), np.zeros(n), np.zeros(n)])
        X_seq = self._to_sequences(X)
        return self.model.predict(X_seq, verbose=0)

    def evaluate(self, X_test, y_test):
        if self.model is None:
            return {}
        y_pred = self.predict(X_test)
        y_true = y_test[self.seq_len - 1:]
        return _eval_report(self.name, y_true, y_pred)

    def save(self, path="models/lstm_model.keras"):
        if self.model:
            self.model.save(path)

    def load(self, path="models/lstm_model.keras"):
        if self.model:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(path)
        return self


# ── 5. Ensemble ───────────────────────────────────────────────────────────────
class EnsembleModel:
    """Soft-voting ensemble of RF + XGB (+ optional LSTM)."""
    def __init__(self, rf: RFModel, xgb_m: XGBModel, lstm: LSTMModel = None):
        self.rf   = rf
        self.xgb  = xgb_m
        self.lstm = lstm
        self.name = "Ensemble (RF+XGB)"

    def predict_proba(self, X):
        p_rf  = self.rf.predict_proba(X)
        p_xgb = self.xgb.predict_proba(X)
        if self.lstm and self.lstm.model:
            p_lstm = self.lstm.predict_proba(X)
            n = min(len(p_rf), len(p_lstm))
            return (p_rf[:n] + p_xgb[:n] + p_lstm) / 3
        return (p_rf + p_xgb) / 2

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_with_confidence(self, X):
        proba = self.predict_proba(X)
        preds = np.argmax(proba, axis=1)
        confs = np.max(proba, axis=1)
        return preds, confs, proba

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return _eval_report(self.name, y_test, y_pred)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _eval_report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")
    cm  = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Suspicious", "Malicious"],
        output_dict=True
    )
    print(f"\n[{name}] Accuracy: {acc:.4f}  F1: {f1:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=["Normal", "Suspicious", "Malicious"]))
    return {"name": name, "accuracy": acc, "f1": f1, "cm": cm, "report": report}
