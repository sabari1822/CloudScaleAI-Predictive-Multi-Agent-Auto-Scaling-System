"""
=====================================================
 Streamlit Dashboard
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Interactive dashboard for visualizing predictions,
 scaling decisions, anomaly detection, cost analysis,
 and global load distribution metrics.

 Data source: Alibaba Cluster Trace (machine_usage.csv)
 Workload = 0.7 × CPU usage + 0.3 × Memory usage
=====================================================
 Run with: streamlit run dashboard/app.py
=====================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, REGION_NAMES, AWS_PRICING

# ====================================================
# Page Configuration
# ====================================================
st.set_page_config(
    page_title="Cloud Auto-Scaling Optimizer",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================================================
# Sidebar
# ====================================================
st.sidebar.title("☁️ Cloud Auto-Scaling")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**AI-Based Predictive Cloud Auto-Scaling Optimizer**

- 🔮 Temporal Fusion Transformer
- 🚨 Anomaly Detection
- 🤖 Multi-Agent Reinforcement Learning
- 🌍 3-Region Distributed Cloud

**Data Source**: Alibaba Cluster Trace  
**Workload**: `0.7 × CPU + 0.3 × Memory`
""")

selected_tab = st.sidebar.radio(
    "Navigation",
    ["📊 Overview", "🔮 Predictions", "⚡ Scaling Decisions",
     "🚨 Anomaly Alerts", "💰 Cost Analysis", "🌍 Global Load",
     "📈 Model Performance"]
)

# ====================================================
# Helper: Load Output Images
# ====================================================
def load_plot(filename):
    """Load a saved plot image from the outputs directory."""
    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        return path
    return None


# ====================================================
# Tab: Overview
# ====================================================
if selected_tab == "📊 Overview":
    st.title("📊 System Overview")
    st.markdown("---")

    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="🌍 Regions", value="3",
                  delta="US, EU, Asia")
    with col2:
        st.metric(label="🤖 RL Agents", value="3",
                  delta="Cooperative MARL")
    with col3:
        st.metric(label="🔮 Forecasting", value="TFT",
                  delta="With Confidence Intervals")
    with col4:
        st.metric(label="🚨 Detection", value="Isolation Forest",
                  delta="Real-time Anomalies")

    st.markdown("---")

    # Alibaba Dataset Info
    st.subheader("📡 Data Source: Alibaba Cluster Trace")
    st.info("""
    **Workload is computed from real cloud infrastructure metrics:**
    
    `workload = 0.7 × CPU usage (%) + 0.3 × Memory usage (%)`
    
    - **Source**: Alibaba Cluster Trace `machine_usage.csv`
    - **Metrics**: CPU utilization, Memory utilization from real production servers
    - **Processing**: Subset of machines selected, averaged across timestamps, scaled to match server capacity
    """)

    st.subheader("System Architecture")
    st.markdown("""
    ```
    Alibaba Trace → Preprocessing → Anomaly Detection → TFT Prediction → MARL Agents → Scaling Decisions
         (CPU+Mem)      (workload)         ↓                    ↓                ↓
                                    Anomaly Flags     Confidence Intervals   Server Actions
                                          ↓                    ↓                ↓
                                    Emergency Scaling   Uncertainty Penalty   Cost Optimization
    ```
    """)

    st.subheader("AWS EC2 Pricing Tiers")
    pricing_data = []
    for tier in AWS_PRICING["tiers"]:
        pricing_data.append({
            "Instance": tier["name"],
            "Capacity (req/s)": tier["capacity"],
            "Cost ($/hr)": f"${tier['cost_per_hour']:.4f}",
        })
    st.table(pd.DataFrame(pricing_data))


# ====================================================
# Tab: Predictions
# ====================================================
elif selected_tab == "🔮 Predictions":
    st.title("🔮 Workload Predictions with Confidence Bands")
    st.markdown("---")

    plot_path = load_plot("traffic_predictions.png")
    if plot_path:
        st.image(plot_path, use_container_width=True)
        st.markdown("""
        **Interpretation:**
        - 🔵 **Blue line**: Actual observed workload (CPU + Memory derived)
        - 🔴 **Red dashed**: TFT predicted workload (50th percentile)
        - 🟦 **Shaded area**: 80% confidence interval (10th–90th percentile)
        - Wider bands indicate higher prediction uncertainty
        """)
    else:
        st.warning("No prediction plots found. Run `python main.py` first.")


# ====================================================
# Tab: Scaling Decisions
# ====================================================
elif selected_tab == "⚡ Scaling Decisions":
    st.title("⚡ Auto-Scaling Decisions per Region")
    st.markdown("---")

    plot_path = load_plot("scaling_decisions.png")
    if plot_path:
        st.image(plot_path, use_container_width=True)
        st.markdown("""
        **Actions Available:**
        | Action | Description | Trigger |
        |--------|-------------|---------|
        | 0 — Decrease | Remove 2 servers | Low workload |
        | 1 — Stay | No change | Stable workload |
        | 2 — Increase | Add 2 servers | Rising workload |
        | 3 — Emergency | Add 5 servers | Anomaly detected |
        """)
    else:
        st.warning("No scaling plots found. Run `python main.py` first.")


# ====================================================
# Tab: Anomaly Alerts
# ====================================================
elif selected_tab == "🚨 Anomaly Alerts":
    st.title("🚨 Anomaly Detection Timeline")
    st.markdown("---")

    plot_path = load_plot("anomaly_timeline.png")
    if plot_path:
        st.image(plot_path, use_container_width=True)
        st.markdown("""
        **How It Works:**
        - Isolation Forest analyzes multi-feature workload patterns
        - Red ✕ markers indicate anomalous workload spikes
        - Anomaly flags trigger emergency scaling actions in MARL agents
        - Features used: raw workload, rolling mean, volatility, rate of change
        """)
    else:
        st.warning("No anomaly plots found. Run `python main.py` first.")


# ====================================================
# Tab: Cost Analysis
# ====================================================
elif selected_tab == "💰 Cost Analysis":
    st.title("💰 Cost vs Performance Analysis")
    st.markdown("---")

    plot_path = load_plot("cost_vs_performance.png")
    if plot_path:
        st.image(plot_path, use_container_width=True)
        st.markdown("""
        **Cost Optimization:**
        - Left: Infrastructure cost per training episode
        - Right: Agent performance (reward) per episode
        - As agents learn, they find the optimal cost-performance balance
        - Reward function includes: performance, AWS cost, overload, uncertainty penalties
        """)
    else:
        st.warning("No cost plots found. Run `python main.py` first.")


# ====================================================
# Tab: Global Load
# ====================================================
elif selected_tab == "🌍 Global Load":
    st.title("🌍 Global Workload Distribution")
    st.markdown("---")

    plot_path = load_plot("global_load_distribution.png")
    if plot_path:
        st.image(plot_path, use_container_width=True)
        st.markdown("""
        **Global Load Balancing:**
        - Stacked area: shows how workload is distributed across regions over time
        - Bar chart: final server allocation per region
        - Load balancer redistributes overflow workload (30%) to regions with spare capacity
        """)
    else:
        st.warning("No load distribution plots found. Run `python main.py` first.")

# ====================================================
# Tab: Model Performance
# ====================================================
elif selected_tab == "📈 Model Performance":
    st.title("📈 Model Performance Evaluation")
    st.markdown("---")

    metrics_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")
    if os.path.exists(metrics_path):
        import json
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        # 1. TFT
        st.header("🔮 Transformer Forecast Metrics")
        cols = st.columns(len(REGION_NAMES))
        for i, region in enumerate(REGION_NAMES):
            with cols[i]:
                st.subheader(f"{region}")
                m = metrics["transformer"][region]
                st.metric("MAE", f"{m['mae']:.0f}")
                st.metric("RMSE", f"{m['rmse']:.0f}")
                st.metric("MAPE", f"{m['mape']:.1f}%")
                st.metric("R² Score", f"{m['r2']:.4f}")

        plot_path = load_plot("error_distribution.png")
        if plot_path:
            st.image(plot_path, use_container_width=True)

        st.markdown("---")

        # 2. Anomaly
        st.header("🚨 Anomaly Detection Metrics")
        cols = st.columns(len(REGION_NAMES))
        for i, region in enumerate(REGION_NAMES):
            with cols[i]:
                st.subheader(f"{region}")
                m = metrics["anomaly"][region]
                st.metric("Detected Anomalies", m["anomalies_detected"])
                st.metric("Anomaly Rate", f"{m['anomaly_rate_pct']}%")
                st.metric("Extreme Spike Detection", f"{m['extreme_detection_rate']}%")

        st.markdown("---")

        # 3. RL
        st.header("🤖 RL Agents Metrics")
        cols = st.columns(len(REGION_NAMES) + 1)
        for i, region in enumerate(REGION_NAMES):
            with cols[i]:
                st.subheader(f"{region}")
                m = metrics["rl"]["per_region"][region]
                st.metric("Avg Reward", f"{m['avg_reward']:.2f}")
                st.metric("Avg Utilization", f"{m['avg_utilization']*100:.1f}%")
                st.metric("Overload Rate", f"{m['overload_rate_pct']}%")
                st.metric("Cost Efficiency", f"{m['cost_efficiency']:.4f}")

        with cols[-1]:
            st.subheader("Global Average")
            g = metrics["rl"]["global"]
            st.metric("Avg Reward", f"{g['avg_reward']:.2f}")
            st.metric("Avg Utilization", f"{g['avg_utilization']*100:.1f}%")
            st.metric("Overload Rate", f"{g['avg_overload_rate']}%")
            st.metric("Cost Efficiency", f"{g['avg_cost_efficiency']:.4f}")

        plot_path2 = load_plot("server_utilization.png")
        if plot_path2:
            st.image(plot_path2, use_container_width=True)

    else:
        st.warning("No evaluation metrics found. Run the main pipeline (python main.py) first.")


# ====================================================
# Footer
# ====================================================
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built with ❤️ using **TFT**, **MARL**, and **Streamlit**"
)
