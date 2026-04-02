"""
=====================================================
 Data Loader Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Handles loading, cleaning, and preprocessing of
 historical traffic data. Splits single traffic
 stream into multi-region data using configurable
 multipliers and timezone offsets.
=====================================================
"""

import pandas as pd
import numpy as np
import sys
import os

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TRAFFIC_CSV, WORKLOAD_CSV, TRAFFIC_COLUMN, TIMESTAMP_COLUMN,
    REGIONS, SEQUENCE_LENGTH, TRAIN_SPLIT
)


def load_raw_data(filepath=None):
    """
    Load the raw workload CSV file and parse timestamps.

    Defaults to workload.csv (Alibaba-derived). Falls back to
    traffic.csv if workload.csv does not exist.

    Args:
        filepath: Path to CSV file (defaults to config path)

    Returns:
        pd.DataFrame with Timestamp and workload columns
    """
    if filepath is None:
        # Prefer workload.csv (Alibaba), fall back to traffic.csv
        import os
        if os.path.exists(WORKLOAD_CSV):
            filepath = WORKLOAD_CSV
        else:
            filepath = TRAFFIC_CSV

    print(f"[DataLoader] Loading data from: {filepath}")
    data = pd.read_csv(filepath)

    # Parse the timestamp column to datetime format
    data[TIMESTAMP_COLUMN] = pd.to_datetime(data[TIMESTAMP_COLUMN])

    # Sort by timestamp to ensure chronological order
    data = data.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    # Handle missing values using forward-fill then backward-fill
    data[TRAFFIC_COLUMN] = data[TRAFFIC_COLUMN].ffill().bfill()

    print(f"[DataLoader] Loaded {len(data)} records")
    print(f"[DataLoader] Date range: {data[TIMESTAMP_COLUMN].min()} to {data[TIMESTAMP_COLUMN].max()}")
    print(f"[DataLoader] Workload range: {data[TRAFFIC_COLUMN].min():.0f} to {data[TRAFFIC_COLUMN].max():.0f}")

    return data


def generate_regional_data(data):
    """
    Split workload into multiple regions using realistic distribution.

    No artificial multipliers or timezone offsets.
    Uses proportional workload splitting.
    """

    print("\n🌍 STEP 2: Generating Regional Workload Data")
    print("-" * 40)

    regional_data = {}

    # Realistic workload distribution (can tune later)
    splits = {
        "US": 0.5,
        "EU": 0.3,
        "Asia": 0.2
    }

    base_workload = data[TRAFFIC_COLUMN].values

    for region_name in REGIONS.keys():
        ratio = splits.get(region_name, 0.33)

        # Apply workload split
        regional_workload = base_workload * ratio

        # Add small noise for realism
        np.random.seed(hash(region_name) % (2**32))
        noise = np.random.normal(0, 0.03, len(regional_workload))
        regional_workload = regional_workload * (1 + noise)

        # Ensure no negative values
        regional_workload = np.maximum(regional_workload, 0)

        regional_df = pd.DataFrame({
            TIMESTAMP_COLUMN: data[TIMESTAMP_COLUMN].values,
            TRAFFIC_COLUMN: regional_workload
        })

        regional_data[region_name] = regional_df

        print(f"[DataLoader] Region '{region_name}': "
              f"ratio={ratio}, mean_workload={regional_workload.mean():.0f}")

    return regional_data


def create_sequences(data_array, sequence_length=None):
    """
    Convert time-series data into windowed sequences for model training.

    Uses a sliding window approach where `sequence_length` past values
    are used to predict the next value.

    Args:
        data_array: 1D numpy array of normalized traffic values
        sequence_length: Number of past time steps (defaults to config)

    Returns:
        X: Input sequences of shape (n_samples, sequence_length, 1)
        y: Target values of shape (n_samples, 1)
    """
    if sequence_length is None:
        sequence_length = SEQUENCE_LENGTH

    X, y = [], []

    for i in range(sequence_length, len(data_array)):
        X.append(data_array[i - sequence_length:i])
        y.append(data_array[i])

    X = np.array(X)
    y = np.array(y)

    # Reshape X to (samples, sequence_length, features)
    if len(X.shape) == 2:
        X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y


def split_train_test(X, y, split_ratio=None):
    """
    Split sequences into training and testing sets.

    Args:
        X: Input sequences
        y: Target values
        split_ratio: Fraction for training (defaults to config)

    Returns:
        X_train, X_test, y_train, y_test
    """
    if split_ratio is None:
        split_ratio = TRAIN_SPLIT

    split_idx = int(split_ratio * len(X))

    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    print(f"[DataLoader] Train/Test split: {len(X_train)}/{len(X_test)} samples")

    return X_train, X_test, y_train, y_test


def display_data_summary(data):
    """
    Print a summary of the loaded dataset.

    Args:
        data: DataFrame with workload data
    """
    print("\n" + "=" * 55)
    print("  Dataset Summary")
    print("=" * 55)
    print(f"\nFirst 5 rows:")
    print(data.head())
    print(f"\nShape: {data.shape}")
    print(f"\nWorkload Statistics:")
    print(data[TRAFFIC_COLUMN].describe())
    print("=" * 55)
