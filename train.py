"""
Train all IDS models and save to disk.
Run this once before launching the Streamlit app.

Usage:
    python train.py
    python train.py --samples 10000 --lstm
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib

# Allow imports from parent dir
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generator import generate_dataset
from utils.preprocessor import prepare_data
from models.models import RFModel, XGBModel, IFModel, LSTMModel, EnsembleModel


def train(n_samples: int = 8000, use_lstm: bool = False, save_data: bool = True):
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ── 1. Generate / load data ───────────────────────────────────────────────
    data_path = "data/network_traffic.csv"
    if os.path.exists(data_path):
        print(f"[Train] Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        print(f"[Train] Generating synthetic dataset ({n_samples} samples)...")
        n_normal = int(n_samples * 0.625)
        n_susp   = int(n_samples * 0.25)
        n_mal    = int(n_samples * 0.125)
        df = generate_dataset(n_normal, n_susp, n_mal)
        if save_data:
            df.to_csv(data_path, index=False)
            print(f"[Train] Saved to {data_path}")

    print(f"\n[Train] Dataset shape: {df.shape}")
    print(df["label"].value_counts().to_string())

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)
    print(f"\n[Train] Train: {X_train.shape} | Test: {X_test.shape}")

    # ── 3. Random Forest ──────────────────────────────────────────────────────
    rf = RFModel()
    rf.train(X_train, y_train)
    rf_metrics = rf.evaluate(X_test, y_test)
    rf.save()

    # ── 4. XGBoost ────────────────────────────────────────────────────────────
    split = int(len(X_train) * 0.85)
    xgb_m = XGBModel()
    xgb_m.train(X_train[:split], y_train[:split],
                 X_train[split:], y_train[split:])
    xgb_metrics = xgb_m.evaluate(X_test, y_test)
    xgb_m.save()

    # ── 5. Isolation Forest ───────────────────────────────────────────────────
    if_m = IFModel(contamination=0.15)
    if_m.train(X_train)
    if_m.save()
    print("[Train] Isolation Forest saved.")

    # ── 6. LSTM (optional) ────────────────────────────────────────────────────
    lstm = None
    if use_lstm:
        try:
            lstm = LSTMModel(input_dim=X_train.shape[1])
            lstm.train(X_train, y_train, epochs=25)
            lstm_metrics = lstm.evaluate(X_test, y_test)
            lstm.save()
        except Exception as e:
            print(f"[Train] LSTM failed: {e} — continuing without it.")
            lstm = None

    # ── 7. Ensemble ───────────────────────────────────────────────────────────
    ensemble = EnsembleModel(rf, xgb_m, lstm)
    ens_metrics = ensemble.evaluate(X_test, y_test)

    # ── 8. Summary ────────────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("TRAINING COMPLETE — Model Summary")
    print("="*50)
    for m in [rf_metrics, xgb_metrics, ens_metrics]:
        print(f"  {m['name']:30s}  Acc: {m['accuracy']:.4f}  F1: {m['f1']:.4f}")
    if use_lstm and lstm:
        print(f"  {'LSTM':30s}  (evaluated above)")
    print("="*50)

    # Save feature importances
    fi = rf.feature_importances()
    from utils.preprocessor import FEATURE_COLS
    fi_df = pd.DataFrame({
        "feature":    FEATURE_COLS,
        "importance": fi
    }).sort_values("importance", ascending=False)
    fi_df.to_csv("models/feature_importances.csv", index=False)
    print("[Train] Feature importances saved to models/feature_importances.csv")

    return ensemble, preprocessor


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--lstm",    action="store_true")
    args = parser.parse_args()
    train(n_samples=args.samples, use_lstm=args.lstm)
