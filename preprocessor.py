"""
Preprocessing pipeline for network traffic data.
Handles feature scaling, encoding, and train/test splitting.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import joblib
import os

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

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


class TrafficPreprocessor:
    def __init__(self, use_pca: bool = False, pca_components: int = 15):
        self.scaler        = StandardScaler()
        self.use_pca       = use_pca
        self.pca           = PCA(n_components=pca_components) if use_pca else None
        self.feature_cols  = FEATURE_COLS
        self.fitted        = False

    def fit_transform(self, df: pd.DataFrame):
        X = df[self.feature_cols].fillna(0).values
        y = df["label"].values

        X_scaled = self.scaler.fit_transform(X)
        if self.use_pca:
            X_scaled = self.pca.fit_transform(X_scaled)

        self.fitted = True
        return X_scaled, y

    def transform(self, df: pd.DataFrame):
        if not self.fitted:
            raise RuntimeError("Preprocessor not fitted yet. Call fit_transform first.")
        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.transform(X)
        if self.use_pca:
            X_scaled = self.pca.transform(X_scaled)
        return X_scaled

    def transform_single(self, packet: dict):
        """Transform a single packet dict for live prediction."""
        row = {col: packet.get(col, 0) for col in self.feature_cols}
        df  = pd.DataFrame([row])
        return self.transform(df)

    def save(self, path: str = "models/preprocessor.pkl"):
        joblib.dump(self, path)
        print(f"[Preprocessor] Saved to {path}")

    @staticmethod
    def load(path: str = "models/preprocessor.pkl"):
        return joblib.load(path)


def prepare_data(df: pd.DataFrame, test_size: float = 0.2):
    preprocessor = TrafficPreprocessor()
    X, y = preprocessor.fit_transform(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    preprocessor.save()
    return X_train, X_test, y_train, y_test, preprocessor
