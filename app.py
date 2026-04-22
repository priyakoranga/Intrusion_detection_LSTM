"""
AI Intrusion Detection System — Streamlit Dashboard
Run:  streamlit run app.py
"""
import os
import sys
import time
import random
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generator import generate_live_packet, generate_dataset
from engine import get_engine
from utils.threat_intel import (
    get_alerts, get_blocked_list, unblock_ip, log_alert
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e1e2e;
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    border: 1px solid #333;
}
.normal   { color: #00ff88; font-size: 1.4rem; font-weight: bold; }
.suspicious { color: #ffa500; font-size: 1.4rem; font-weight: bold; }
.malicious  { color: #ff4444; font-size: 1.4rem; font-weight: bold; }
.risk-bar { height: 12px; border-radius: 6px; background: #333; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "live_log"    not in st.session_state: st.session_state.live_log    = []
if "live_running" not in st.session_state: st.session_state.live_running = False
if "stats"       not in st.session_state:
    st.session_state.stats = {"normal": 0, "suspicious": 0, "malicious": 0, "blocked": 0}

LABEL_COLORS = {"Normal": "#00ff88", "Suspicious": "#ffa500", "Malicious": "#ff4444"}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/firewall.png", width=60)
    st.title("IDS Control Panel")
    st.divider()

    page = st.radio("Navigate", [
        "Live Monitor",
        "Batch Analysis",
        "Threat Alerts",
        "Blocked IPs",
        "Analytics",
        "Model Info",
    ])
    st.divider()

    block_threshold = st.slider("Auto-block threshold", 0.5, 1.0, 0.85, 0.05,
                                help="Block IPs with malicious confidence above this")
    sim_speed = st.slider("Simulation speed (sec)", 0.3, 3.0, 1.0, 0.1)
    st.divider()
    st.caption("AI IDS v1.0 | Streamlit + Python")

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🛡️ AI Intrusion Detection System")
st.caption(f"Real-time network traffic classification | {datetime.now():%Y-%m-%d %H:%M:%S}")

# ── Top metrics ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
s = st.session_state.stats
c1.metric("Total Analysed",  sum(s.values()))
c2.metric("Normal",          s["normal"],     delta=None)
c3.metric("Suspicious",      s["suspicious"], delta=f"+{s['suspicious']}" if s["suspicious"] else None)
c4.metric("Malicious / Blocked", f"{s['malicious']} / {s['blocked']}",
          delta=f"🔴 {s['malicious']}" if s["malicious"] else None)

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Live Monitor
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Live Monitor":
    st.subheader("Live Traffic Monitor")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("▶ Start Live Simulation", type="primary",
                     disabled=st.session_state.live_running):
            st.session_state.live_running = True
    with col_b:
        if st.button("⏹ Stop", disabled=not st.session_state.live_running):
            st.session_state.live_running = False

    status_box   = st.empty()
    gauge_col, log_col = st.columns([1, 2])
    gauge_ph     = gauge_col.empty()
    log_ph       = log_col.empty()

    if st.session_state.live_running:
        engine = get_engine()
        for _ in range(200):   # max 200 packets per session
            if not st.session_state.live_running:
                break

            pkt    = generate_live_packet()
            result = engine.classify_packet(pkt)
            label  = result["label_name"]
            conf   = result["confidence"]
            risk   = result["risk_score"]

            # Update stats
            key = label.lower()
            st.session_state.stats[key] = st.session_state.stats.get(key, 0) + 1
            if result["blocked"]:
                st.session_state.stats["blocked"] += 1

            # Append to live log
            st.session_state.live_log.append({
                "Time":        result["timestamp"],
                "Src IP":      result["src_ip"],
                "Dst IP":      result["dst_ip"],
                "Src Port":    int(result["src_port"]),
                "Dst Port":    int(result["dst_port"]),
                "Label":       label,
                "Confidence":  f"{conf:.1%}",
                "Risk Score":  risk,
                "Attack Type": result["attack_type"],
                "Blocked":     "🔴 YES" if result["blocked"] else "",
            })
            st.session_state.live_log = st.session_state.live_log[-100:]

            # Status
            color = LABEL_COLORS[label]
            status_box.markdown(
                f"<h3 style='color:{color}'>● {label} | Confidence: {conf:.1%} | "
                f"Risk: {risk}/100 | Src: {result['src_ip']}</h3>",
                unsafe_allow_html=True,
            )

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": color},
                    "steps": [
                        {"range": [0, 33],  "color": "#1a3a1a"},
                        {"range": [33, 66], "color": "#3a2a00"},
                        {"range": [66, 100],"color": "#3a0000"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 2},
                        "thickness": 0.75,
                        "value": block_threshold * 100,
                    },
                },
            ))
            fig_gauge.update_layout(height=250, margin=dict(l=10,r=10,t=30,b=10),
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    font_color="white")
            gauge_ph.plotly_chart(fig_gauge, use_container_width=True)

            # Log table
            log_df = pd.DataFrame(st.session_state.live_log[::-1][:20])
            log_ph.dataframe(log_df, use_container_width=True, height=300)

            time.sleep(sim_speed)

        st.session_state.live_running = False
        status_box.success("Simulation complete.")

    elif st.session_state.live_log:
        st.dataframe(pd.DataFrame(st.session_state.live_log[::-1]),
                     use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Batch Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Batch Analysis":
    st.subheader("Batch Traffic Analysis")
    st.write("Upload a CSV or generate a synthetic batch for analysis.")

    col1, col2 = st.columns(2)
    with col1:
        uploaded = st.file_uploader("Upload CSV (network traffic)", type=["csv"])
    with col2:
        n_rows = st.number_input("Or generate N synthetic rows", 100, 5000, 500, 100)
        gen_btn = st.button("Generate + Analyse")

    df_input = None
    if uploaded:
        df_input = pd.read_csv(uploaded)
        st.info(f"Loaded {len(df_input)} rows")
    elif gen_btn:
        with st.spinner("Generating traffic..."):
            df_input = generate_dataset(
                n_normal=int(n_rows * 0.6),
                n_suspicious=int(n_rows * 0.25),
                n_malicious=int(n_rows * 0.15),
            )

    if df_input is not None:
        engine = get_engine()
        with st.spinner("Classifying traffic..."):
            results = engine.classify_batch(df_input)

        st.success(f"Classified {len(results)} packets")

        # Summary pie
        counts = results["predicted_label_name"].value_counts().reset_index()
        counts.columns = ["Label", "Count"]
        col_pie, col_bar = st.columns(2)

        with col_pie:
            fig_pie = px.pie(counts, names="Label", values="Count",
                             color="Label",
                             color_discrete_map=LABEL_COLORS,
                             title="Traffic Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            fig_bar = px.histogram(results, x="risk_score",
                                   color="predicted_label_name",
                                   color_discrete_map=LABEL_COLORS,
                                   title="Risk Score Distribution",
                                   nbins=30)
            st.plotly_chart(fig_bar, use_container_width=True)

        # Table
        display_cols = [
            c for c in ["timestamp","src_ip","dst_ip","predicted_label_name",
                        "confidence","risk_score","attack_type"]
            if c in results.columns
        ]
        st.dataframe(results[display_cols].head(200), use_container_width=True)

        # Download
        csv = results.to_csv(index=False).encode()
        st.download_button("Download Results CSV", csv, "ids_results.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Threat Alerts
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Threat Alerts":
    st.subheader("Threat Alert Log")
    alerts = get_alerts(100)
    if not alerts:
        st.info("No alerts yet. Start the live monitor or run a batch analysis.")
    else:
        df_alerts = pd.DataFrame(alerts)
        st.dataframe(df_alerts[::-1], use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                df_alerts["label"].value_counts().reset_index(),
                x="label", y="count",
                color="label",
                color_discrete_map=LABEL_COLORS,
                title="Alerts by Label",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.histogram(df_alerts, x="confidence", nbins=20,
                                title="Confidence Distribution of Alerts")
            st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Blocked IPs
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Blocked IPs":
    st.subheader("Blocked IP Addresses")
    blocked = get_blocked_list()

    if not blocked:
        st.info("No IPs blocked yet.")
    else:
        st.warning(f"{len(blocked)} IPs currently blocked")
        rows = [{"IP": ip, **info} for ip, info in blocked.items()]
        df_b = pd.DataFrame(rows)
        st.dataframe(df_b, use_container_width=True)

        st.subheader("Unblock an IP")
        ip_to_unblock = st.text_input("Enter IP to unblock")
        if st.button("Unblock") and ip_to_unblock:
            unblock_ip(ip_to_unblock)
            st.success(f"Unblocked {ip_to_unblock}")
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Analytics
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Analytics":
    st.subheader("Traffic Analytics")

    if not st.session_state.live_log:
        st.info("Run the live monitor first to generate data.")
    else:
        df_log = pd.DataFrame(st.session_state.live_log)

        col1, col2 = st.columns(2)
        with col1:
            counts = df_log["Label"].value_counts().reset_index()
            counts.columns = ["Label", "Count"]
            fig = px.pie(counts, names="Label", values="Count",
                         color="Label", color_discrete_map=LABEL_COLORS,
                         title="Label Distribution")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.bar(
                df_log["Attack Type"].value_counts().reset_index(),
                x="Attack Type", y="count",
                title="Attack Types",
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Risk over time
        df_log["Risk Score"] = pd.to_numeric(df_log["Risk Score"], errors="coerce")
        fig3 = px.line(df_log.tail(50), x="Time", y="Risk Score",
                       color="Label", color_discrete_map=LABEL_COLORS,
                       title="Risk Score Over Time")
        st.plotly_chart(fig3, use_container_width=True)

        # Top IPs
        st.subheader("Top Source IPs")
        top_ips = df_log[df_log["Label"] != "Normal"]["Src IP"].value_counts().head(10)
        st.bar_chart(top_ips)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Info
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Model Info":
    st.subheader("Model Information")

    st.markdown("""
    ### Models in this IDS

    | Model | Type | Role |
    |---|---|---|
    | Random Forest | Supervised | Multi-class classification |
    | XGBoost | Supervised | Multi-class classification |
    | Isolation Forest | Unsupervised | Anomaly detection |
    | LSTM | Deep Learning | Sequential pattern detection |
    | Ensemble | Combined | Final prediction (RF + XGB + LSTM) |

    ### Labels
    - **Normal** — Legitimate traffic
    - **Suspicious** — Unusual patterns (Probe, R2L attacks)
    - **Malicious** — Active attack (DoS, U2R)

    ### Auto-blocking
    An IP is automatically blocked when:
    - Label = **Malicious**
    - Confidence ≥ **block threshold** (set in sidebar)
    """)

    # Feature importances
    fi_path = "models/feature_importances.csv"
    if os.path.exists(fi_path):
        fi_df = pd.read_csv(fi_path).head(15)
        fig = px.bar(fi_df, x="importance", y="feature", orientation="h",
                     title="Top 15 Feature Importances (Random Forest)")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Train the models first to see feature importances.")

    # Retrain button
    st.divider()
    st.subheader("Retrain Models")
    n_train  = st.number_input("Training samples", 2000, 50000, 8000, 1000)
    use_lstm = st.checkbox("Include LSTM (requires TensorFlow, slower)")
    if st.button("Retrain Now", type="primary"):
        with st.spinner("Training all models... this may take a few minutes."):
            from train import train
            train(n_samples=n_train, use_lstm=use_lstm)
        st.success("Training complete! Models saved.")
        st.rerun()
