# AI-Based Predictive Cloud Auto-Scaling Optimizer

> **Transformer Forecasting & Multi-Agent Reinforcement Learning**

An intelligent distributed cloud auto-scaling system that predicts workload using a **Temporal Fusion Transformer**, detects traffic anomalies with **Isolation Forest**, and learns cooperative multi-region scaling policies using **Multi-Agent Deep Q-Networks**.

---

## Features

| Feature | Technology |
|---------|-----------|
| Traffic Forecasting with Confidence Intervals | Temporal Fusion Transformer (PyTorch) |
| Anomaly Detection | Isolation Forest (Scikit-learn) |
| Cooperative Multi-Region Scaling | Multi-Agent Deep Q-Network (PyTorch) |
| Cost Optimization | Real AWS EC2 On-Demand Pricing |
| Cloud Simulation | 3-Region Environment (US, EU, Asia) |
| Interactive Dashboard | Streamlit |

---

## Project Structure

```
AI_AUTO_DMND/
│
├── data/
│   └── traffic.csv              # Historical traffic dataset
│
├── models/
│   ├── transformer_model.py     # Temporal Fusion Transformer (TFT)
│   ├── marl_agent.py            # Multi-Agent DQN system
│   └── anomaly_detector.py      # Isolation Forest detector
│
├── environment/
│   ├── cloud_env.py             # Single region simulator
│   └── multi_region_env.py      # Multi-region coordinator
│
├── training/
│   ├── train_transformer.py     # TFT training pipeline
│   └── train_marl.py            # MARL cooperative training
│
├── utils/
│   ├── data_loader.py           # Data loading & preprocessing
│   ├── scaler.py                # Normalization utilities
│   └── pricing.py               # AWS EC2 pricing engine
│
├── visualization/
│   └── plots.py                 # All visualization functions
│
├── dashboard/
│   └── app.py                   # Streamlit interactive dashboard
│
├── outputs/                     # Generated plots (auto-created)
├── saved_models/                # Trained model weights (auto-created)
├── config.py                    # Central configuration
├── main.py                      # End-to-end pipeline
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Install Dependencies

```bash
cd AI_AUTO_DMND
python -m venv venv
source venv/bin/activate      # macOS/Linux
pip install -r requirements.txt
```

---

## How to Run

### Run the Full Pipeline

```bash
python main.py
```

This will execute the complete workflow:
1. Load and preprocess traffic data
2. Generate 3-region traffic patterns (US, EU, Asia)
3. Detect anomalies using Isolation Forest
4. Train Temporal Fusion Transformer per region
5. Train Multi-Agent RL for cooperative scaling
6. Generate all visualizations in `outputs/`
7. Save trained models in `saved_models/`

### Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Navigate to `http://localhost:8501` to view the interactive dashboard.

---

## System Architecture

```
┌──────────────────────────────────────────────────┐
│                  Traffic Data                     │
│              (traffic.csv - 2793 records)         │
└─────────────────────┬────────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────────┐
│           Data Preprocessing & Splitting          │
│  US (1.0x) │ EU (0.7x) │ Asia (0.5x) regions    │
└─────────────────────┬────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
┌────────────┐ ┌────────────┐ ┌────────────────────┐
│  Anomaly   │ │    TFT     │ │  Confidence        │
│  Detection │ │ Prediction │ │  Intervals         │
│ (IsoForest)│ │ (Quantile) │ │ (10%, 50%, 90%)    │
└─────┬──────┘ └─────┬──────┘ └─────┬──────────────┘
      │              │              │
      ▼              ▼              ▼
┌──────────────────────────────────────────────────┐
│          Multi-Agent RL Environment               │
│  ┌──────┐   ┌──────┐   ┌──────┐                 │
│  │US Agt│   │EU Agt│   │Asia  │ ← Shared Buffer │
│  │ DQN  │   │ DQN  │   │ DQN  │                 │
│  └──┬───┘   └──┬───┘   └──┬───┘                 │
│     │          │          │                       │
│  Actions: Decrease|Stay|Increase|Emergency        │
└─────────────────────┬────────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────────┐
│          Global Load Balancer                     │
│    Redistributes overflow traffic (30%)           │
│    across regions with spare capacity             │
└──────────────────────────────────────────────────┘
```

---

## Key Components

### Temporal Fusion Transformer (TFT)
- Multi-head self-attention with Gated Residual Networks
- Quantile regression outputs (10th, 50th, 90th percentiles)
- Provides uncertainty-aware forward-looking predictions

### Isolation Forest Anomaly Detection
- Multi-feature analysis: raw traffic, rolling mean, volatility, rate of change
- Flags anomalous spikes before they reach the RL agents
- Triggers emergency scaling actions

### Multi-Agent Deep Q-Network (MARL)
- One agent per cloud region with shared experience replay
- Double DQN with target networks for stable training
- Emergency scale-up action gated by anomaly detection
- Reward function: performance - cost - overload - uncertainty

### AWS Pricing Integration
Real EC2 on-demand pricing tiers:
| Instance | Capacity | Cost/hr |
|----------|----------|---------|
| t3.micro | 500 | $0.0104 |
| t3.medium | 1000 | $0.0416 |
| m5.large | 2000 | $0.096 |
| m5.xlarge | 4000 | $0.192 |
| c5.2xlarge | 8000 | $0.34 |
| c5.4xlarge | 16000 | $0.68 |

---

## Generated Outputs

After running `python main.py`:

| File | Description |
|------|-------------|
| `outputs/traffic_predictions.png` | Actual vs Predicted with confidence intervals |
| `outputs/scaling_decisions.png` | Server allocation per region over time |
| `outputs/cost_vs_performance.png` | Cost and reward trends during training |
| `outputs/anomaly_timeline.png` | Traffic with anomaly markers |
| `outputs/global_load_distribution.png` | Traffic and server distribution |
| `saved_models/tft_*.pth` | Trained TFT models per region |
| `saved_models/agent_*.pth` | Trained RL agent models per region |

---

## Technologies Used

- **Python 3.9+**
- **PyTorch** — Transformer and MARL models
- **TensorFlow/Keras** — Available as alternative backend
- **NumPy & Pandas** — Data manipulation
- **Matplotlib** — Visualization
- **Scikit-learn** — Isolation Forest anomaly detection
- **Streamlit** — Interactive dashboard

---

## License

This project is developed for academic purposes as a final year computer science project.
