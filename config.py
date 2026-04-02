"""
=====================================================
 Configuration File
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Central configuration for all modules including
 data paths, model hyperparameters, RL settings,
 region definitions, and AWS pricing tiers.
=====================================================
"""

import os

# ====================================================
# Project Paths
# ====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

TRAFFIC_CSV = os.path.join(DATA_DIR, "traffic.csv")
WORKLOAD_CSV = os.path.join(DATA_DIR, "workload.csv")
MACHINE_USAGE_CSV = os.path.join(DATA_DIR, "machine_usage.csv")

# ====================================================
# Data Configuration
# ====================================================
SEQUENCE_LENGTH = 24          # Number of past time steps for prediction
PREDICTION_HORIZON = 1        # Number of future steps to predict
TRAIN_SPLIT = 0.8             # 80% train, 20% test
TRAFFIC_COLUMN = "workload"   # Column name for workload data (was "TrafficCount")
TIMESTAMP_COLUMN = "Timestamp"

# Alibaba Dataset Configuration
USE_SUBSET = True             # Use a small subset for memory efficiency
SUBSET_MACHINES = 5           # Number of machines to include from Alibaba trace
WORKLOAD_SCALE_FACTOR = 500   # Scale 0-100 workload to match server capacity range

# ====================================================
# Region Definitions
# ====================================================
# Each region has a traffic multiplier and timezone
# offset (in hours) to simulate realistic patterns.
REGIONS = {
    "US": {
        "min_servers": 1,
        "max_servers": 200,   # increased for heavy load
        "initial_servers": 10,
    },
    "EU": {
        "min_servers": 1,
        "max_servers": 120,
        "initial_servers": 8,
    },
    "Asia": {
        "min_servers": 1,
        "max_servers": 100,
        "initial_servers": 6,
    },
}

REGION_NAMES = list(REGIONS.keys())

# ====================================================
# Transformer Model Hyperparameters
# ====================================================
TFT_CONFIG = {
    "d_model": 64,              # Model embedding dimension
    "n_heads": 4,               # Number of attention heads
    "n_encoder_layers": 2,      # Transformer encoder layers
    "d_ff": 128,                # Feed-forward hidden dimension
    "dropout": 0.1,             # Dropout rate
    "quantiles": [0.1, 0.5, 0.9],  # Prediction quantiles (10%, 50%, 90%)
    "epochs": 20,               # Training epochs
    "batch_size": 32,           # Training batch size
    "learning_rate": 1e-3,      # Adam learning rate
}

# ====================================================
# Anomaly Detection Configuration
# ====================================================
ANOMALY_CONFIG = {
    "contamination": 0.05,      # Expected fraction of anomalies (5%)
    "n_estimators": 100,        # Number of trees in Isolation Forest
    "random_state": 42,
}

# ====================================================
# Multi-Agent RL Hyperparameters
# ====================================================
MARL_CONFIG = {
    "state_dim": 4,             # [traffic, servers, anomaly_flag, confidence]
    "action_dim": 4,            # [decrease, stay, increase, emergency_scale]
    "hidden_dim": 128,          # Hidden layer size in Q-network
    "gamma": 0.99,              # Discount factor
    "epsilon_start": 1.0,       # Initial exploration rate
    "epsilon_end": 0.05,        # Minimum exploration rate
    "epsilon_decay": 0.995,     # Exploration decay per episode
    "learning_rate": 1e-3,      # Adam learning rate
    "batch_size": 64,           # Training batch size
    "replay_buffer_size": 10000,  # Shared replay buffer capacity
    "target_update_freq": 10,   # Target network update frequency (episodes)
    "num_episodes": 200,        # Total training episodes
    "max_steps_per_episode": 100,  # Max steps per episode
}

# ====================================================
# Cloud Environment Configuration
# ====================================================
ENV_CONFIG = {
    "server_capacity": 5000,     # Max workload units a single server can handle
    "overload_threshold": 0.9,  # 90% capacity triggers overload
    "latency_base_ms": 10,      # Base latency in milliseconds
    "latency_per_load": 50,     # Additional latency per unit of load ratio
    "scale_step": 2,            # Servers added/removed per action
    "emergency_scale_step": 5,  # Servers added during emergency
}

# ====================================================
# AWS EC2 On-Demand Pricing Tiers (USD/hour)
# ====================================================
# Based on real AWS EC2 on-demand pricing (us-east-1)
AWS_PRICING = {
    "tiers": [
        {"name": "t3.micro",     "capacity": 500,   "cost_per_hour": 0.0104},
        {"name": "t3.medium",    "capacity": 1000,  "cost_per_hour": 0.0416},
        {"name": "m5.large",     "capacity": 2000,  "cost_per_hour": 0.096},
        {"name": "m5.xlarge",    "capacity": 4000,  "cost_per_hour": 0.192},
        {"name": "c5.2xlarge",   "capacity": 8000,  "cost_per_hour": 0.34},
        {"name": "c5.4xlarge",   "capacity": 16000, "cost_per_hour": 0.68},
    ],
    "base_cost_per_server": 0.096,  # Default cost per server per hour (m5.large)
}

# ====================================================
# Reward Function Weights
# ====================================================
REWARD_WEIGHTS = {
    "performance": 1.0,         # Weight for performance reward
    "cost_penalty": 3.0,        # Weight for infrastructure cost penalty
    "overload_penalty": 20.0,   # Weight for system overload penalty
    "uncertainty_penalty": 0.3, # Weight for high-uncertainty penalty
}

# ====================================================
# Visualization Configuration
# ====================================================
PLOT_CONFIG = {
    "figsize": (14, 6),
    "dpi": 150,
    "style": "seaborn-v0_8-darkgrid",
    "colors": {
        "US": "#2196F3",        # Blue
        "EU": "#4CAF50",        # Green
        "Asia": "#FF9800",      # Orange
        "actual": "#1565C0",
        "predicted": "#E53935",
        "confidence": "#BBDEFB",
        "anomaly": "#D32F2F",
    },
}
