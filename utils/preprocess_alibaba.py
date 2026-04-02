"""
=====================================================
 Alibaba Cluster Trace Preprocessor
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Preprocesses Alibaba's machine_usage.csv into a clean
 workload time-series. Handles the large file efficiently
 using chunked reading and selects a configurable subset
 of machines.

 Workload formula:
   workload = 0.7 * cpu_util + 0.3 * mem_util

 Output: data/workload.csv  (Timestamp, workload)
=====================================================
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MACHINE_USAGE_CSV, WORKLOAD_CSV,
    USE_SUBSET, SUBSET_MACHINES, WORKLOAD_SCALE_FACTOR
)

# Column names for the Alibaba machine_usage.csv (no header in file)
COLUMN_NAMES = [
    "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
    "mem_gps", "mpki", "net_in", "net_out", "disk_io_percent"
]


def discover_machine_ids(filepath, n_machines=5, chunk_size=50000):
    """
    Scan the file in chunks to discover the first N unique machine IDs.

    Args:
        filepath: Path to machine_usage.csv
        n_machines: Number of machines to select
        chunk_size: Rows per chunk for memory-efficient reading

    Returns:
        List of machine_id strings
    """
    machine_ids = set()

    for chunk in pd.read_csv(filepath, header=None, names=COLUMN_NAMES,
                             chunksize=chunk_size, usecols=["machine_id"]):
        machine_ids.update(chunk["machine_id"].unique())
        if len(machine_ids) >= n_machines:
            break

    selected = sorted(list(machine_ids))[:n_machines]
    print(f"[Preprocess] Selected {len(selected)} machines: {selected}")
    return selected


def load_subset(filepath, machine_ids, chunk_size=50000):
    """
    Load rows for selected machines using chunked reading.
    Only keeps columns needed for workload computation.

    Args:
        filepath: Path to machine_usage.csv
        machine_ids: List of machine IDs to include
        chunk_size: Rows per chunk

    Returns:
        DataFrame with time_stamp, cpu_util_percent, mem_util_percent
    """
    machine_set = set(machine_ids)
    frames = []

    use_cols = ["machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent"]

    print(f"[Preprocess] Reading data for {len(machine_ids)} machines (chunked)...")
    total_rows = 0

    for chunk in pd.read_csv(filepath, header=None, names=COLUMN_NAMES,
                             chunksize=chunk_size, usecols=use_cols):
        filtered = chunk[chunk["machine_id"].isin(machine_set)]
        if len(filtered) > 0:
            frames.append(filtered)
            total_rows += len(filtered)

        # Memory guard: stop after collecting enough data
        if total_rows > 500000:
            print(f"[Preprocess] Reached {total_rows} rows, stopping early for memory safety")
            break

    if not frames:
        raise ValueError(
            f"No data found for machines {machine_ids} in {filepath}. "
            "Check that machine_usage.csv is not empty."
        )

    df = pd.concat(frames, ignore_index=True)
    print(f"[Preprocess] Loaded {len(df)} rows for selected machines")
    return df


def compute_workload(df, scale_factor=None):
    """
    Compute the workload metric from CPU and memory usage.

    workload = (0.7 * cpu_util + 0.3 * mem_util) * scale_factor

    The scale factor maps the 0–100 percentage range to a range
    compatible with the RL environment's server capacity logic.

    Args:
        df: DataFrame with cpu_util_percent and mem_util_percent
        scale_factor: Multiplier for workload values

    Returns:
        DataFrame with Timestamp and workload columns
    """
    if scale_factor is None:
        scale_factor = WORKLOAD_SCALE_FACTOR

    # Convert utilization columns to numeric, coerce errors to NaN
    df["cpu_util_percent"] = pd.to_numeric(df["cpu_util_percent"], errors="coerce")
    df["mem_util_percent"] = pd.to_numeric(df["mem_util_percent"], errors="coerce")

    # Drop rows with missing utilization data
    df = df.dropna(subset=["cpu_util_percent", "mem_util_percent"])

    # Compute raw workload (0–100 scale)
    df["workload_raw"] = 0.7 * df["cpu_util_percent"] + 0.3 * df["mem_util_percent"]

    # Group by timestamp and average across machines
    grouped = df.groupby("time_stamp").agg(
        workload_raw=("workload_raw", "mean")
    ).reset_index()

    # Sort by timestamp
    grouped = grouped.sort_values("time_stamp").reset_index(drop=True)

    # Scale workload to match capacity range
    grouped["workload"] = (
    grouped["workload_raw"] / grouped["workload_raw"].max()
) * 20000

    # Ensure non-negative
    grouped["workload"] = grouped["workload"].clip(lower=0)

    # Create synthetic datetime timestamps (30-min intervals like original traffic.csv)
    start_date = pd.Timestamp("2020-01-20 00:00:00")
    n_points = len(grouped)
    timestamps = pd.date_range(start=start_date, periods=n_points, freq="30min")

    result = pd.DataFrame({
        "Timestamp": timestamps[:n_points],
        "workload": grouped["workload"].values[:n_points]
    })

    print(f"[Preprocess] Generated {len(result)} workload data points")
    print(f"[Preprocess] Workload range: {result['workload'].min():.1f} to {result['workload'].max():.1f}")
    print(f"[Preprocess] Workload mean: {result['workload'].mean():.1f}")

    return result


def preprocess_alibaba(force=False):
    """
    Main preprocessing function. Converts Alibaba machine_usage.csv
    into a clean workload time-series CSV.

    Args:
        force: If True, regenerate even if workload.csv already exists

    Returns:
        Path to the generated workload.csv
    """
    output_path = WORKLOAD_CSV

    # Skip if already preprocessed (unless forced)
    if os.path.exists(output_path) and not force:
        print(f"[Preprocess] workload.csv already exists at: {output_path}")
        print(f"[Preprocess] Skipping preprocessing (use force=True to regenerate)")
        return output_path

    print("\n" + "=" * 55)
    print("  Preprocessing Alibaba Cluster Trace Dataset")
    print("=" * 55)

    # Check that source file exists
    if not os.path.exists(MACHINE_USAGE_CSV):
        raise FileNotFoundError(
            f"machine_usage.csv not found at: {MACHINE_USAGE_CSV}\n"
            "Please download the Alibaba Cluster Trace dataset and "
            "place machine_usage.csv in the data/ directory."
        )

    # Step 1: Discover machine IDs
    n_machines = SUBSET_MACHINES if USE_SUBSET else 5
    machine_ids = discover_machine_ids(MACHINE_USAGE_CSV, n_machines)

    # Step 2: Load subset of data
    df = load_subset(MACHINE_USAGE_CSV, machine_ids)

    # Step 3: Compute workload time-series
    workload_df = compute_workload(df)

    # Step 4: Save to CSV
    os.makedirs(DATA_DIR, exist_ok=True)
    workload_df.to_csv(output_path, index=False)

    print(f"\n[Preprocess] ✅ Saved workload.csv to: {output_path}")
    print(f"[Preprocess] Columns: {list(workload_df.columns)}")
    print(f"[Preprocess] Shape: {workload_df.shape}")

    return output_path


if __name__ == "__main__":
    preprocess_alibaba(force=True)
