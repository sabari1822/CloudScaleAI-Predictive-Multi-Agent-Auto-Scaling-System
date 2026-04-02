"""
=====================================================
 Main Pipeline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 End-to-end pipeline that orchestrates:
   1. Alibaba dataset preprocessing (if needed)
   2. Data loading and regional splitting
   3. Anomaly detection on workload data
   4. Temporal Fusion Transformer training and
      prediction with confidence intervals
   5. Multi-Agent RL cooperative training
   6. Evaluation of all models
   7. Visualization of all results
   8. Saving trained models
=====================================================
 Run with: python main.py
=====================================================
"""

import os
import sys
import numpy as np
import warnings

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging

from config import (
    REGION_NAMES, OUTPUT_DIR, MODEL_DIR, TRAFFIC_COLUMN, WORKLOAD_CSV, ENV_CONFIG
)
from utils.data_loader import load_raw_data, generate_regional_data, display_data_summary
from utils.preprocess_alibaba import preprocess_alibaba
from models.anomaly_detector import TrafficAnomalyDetector
from training.train_transformer import train_all_regions
from training.train_marl import train_marl
from visualization.plots import (
    plot_traffic_predictions,
    plot_scaling_decisions,
    plot_cost_vs_performance,
    plot_anomaly_timeline,
    plot_global_load_distribution,
    plot_error_distribution,
    plot_server_utilization,
)
from evaluation.evaluate_models import run_full_evaluation


def main():
    """
    Main pipeline: orchestrates the complete AI-based
    cloud auto-scaling optimization workflow.
    """

    print("\n" + "=" * 60)
    print("  🚀 AI-Based Predictive Cloud Auto-Scaling Optimizer")
    print("  Transformer Forecasting & Multi-Agent RL")
    print("  Data Source: Alibaba Cluster Trace (CPU + Memory)")
    print("=" * 60)

    # Ensure output directories exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ====================================================
    # Step 0: Preprocess Alibaba Dataset (if needed)
    # ====================================================
    print("\n📡 STEP 0: Checking Alibaba Dataset")
    print("-" * 40)
    if not os.path.exists(WORKLOAD_CSV):
        print("[Main] workload.csv not found, running preprocessing...")
        preprocess_alibaba()
    else:
        print(f"[Main] workload.csv found at: {WORKLOAD_CSV}")

    # ====================================================
    # Step 1: Load and Preprocess Dataset
    # ====================================================
    print("\n📂 STEP 1: Loading Workload Dataset")
    print("-" * 40)
    raw_data = load_raw_data()
    display_data_summary(raw_data)

    # ====================================================
    # Step 2: Generate Regional Workload Data
    # ====================================================
    print("\n🌍 STEP 2: Generating Regional Workload Data")
    print("-" * 40)
    regional_data = generate_regional_data(raw_data)

    for name in REGION_NAMES:
        workload = regional_data[name][TRAFFIC_COLUMN].values
        print(f"  {name}: {len(workload)} data points, "
              f"range [{workload.min():.0f}, {workload.max():.0f}]")

    # ====================================================
    # Step 3: Anomaly Detection
    # ====================================================
    print("\n🚨 STEP 3: Running Anomaly Detection")
    print("-" * 40)
    anomaly_detector = TrafficAnomalyDetector()

    anomaly_flags_per_region = {}
    anomaly_details = {}

    for name in REGION_NAMES:
        workload = regional_data[name][TRAFFIC_COLUMN].values
        print(f"\n  Processing region: {name}")

        # Fit and detect anomalies
        anomaly_detector.fit(workload)
        result = anomaly_detector.detect(workload)

        anomaly_flags_per_region[name] = result["flags"]
        anomaly_details[name] = result

        # Print summary
        summary = anomaly_detector.get_anomaly_summary(workload, result["flags"])
        print(f"    Anomalies: {summary['anomaly_count']} "
              f"({summary['anomaly_percentage']:.1f}%)")
        print(f"    Anomaly mean workload: {summary['anomaly_mean_workload']:.0f}")

    # ====================================================
    # Step 4: Train Temporal Fusion Transformer
    # ====================================================
    print("\n🔮 STEP 4: Training Temporal Fusion Transformer")
    print("-" * 40)
    tft_results, scaler = train_all_regions(regional_data)

    # ====================================================
    # Step 5: Prepare Data for MARL Training
    # ====================================================
    print("\n🤖 STEP 5: Preparing MARL Training Data")
    print("-" * 40)

    # Use TFT predictions as input to MARL agents
    predicted_workload = {}
    confidence_per_region = {}

    for name in REGION_NAMES:
        result = tft_results[name]
        pred_median = result["predictions"]["median"]
        conf_width = result["confidence_widths"]

        # Normalize confidence to [0, 1] (1 = high confidence, 0 = low)
        max_width = conf_width.max() if conf_width.max() > 0 else 1.0
        confidence = 1.0 - (conf_width / max_width)

        predicted_workload[name] = pred_median
        confidence_per_region[name] = confidence

        # Trim anomaly flags to match prediction array length
        anomaly_flags_per_region[name] = anomaly_flags_per_region[name][-len(pred_median):]

        print(f"  {name}: {len(pred_median)} predictions, "
              f"avg confidence: {confidence.mean():.3f}")

    # ====================================================
    # Step 6: Evaluate Scaling Methods (RL + Baselines)
    # ====================================================
    from baselines.run_baseline import run_baseline
    
    MODES = ["rl", "threshold", "ml"]
    all_results = {}
    all_scaling_history = {}
    
    for mode in MODES:
        if mode == "rl":
            print("\n🎮 STEP 6a: Training MARL System")
            print("-" * 40)
            res = train_marl(
                predicted_workload,
                anomaly_flags_per_region,
                confidence_per_region
            )
            marl_results = res # needed for legacy plotting
            
            print("\n📊 STEP 6b: Evaluating RL Performance")
            metrics, history = run_baseline(
                mode, predicted_workload, anomaly_flags_per_region, confidence_per_region, res["marl_system"]
            )
            all_results["rl"] = metrics
            all_scaling_history["rl"] = history
        else:
            print(f"\n📊 STEP 6b: Evaluating {mode.upper()} Baseline")
            print("-" * 40)
            metrics, history = run_baseline(
                mode, predicted_workload, anomaly_flags_per_region, confidence_per_region
            )
            all_results[mode] = metrics
            all_scaling_history[mode] = history

    # ====================================================
    # Step 7: Evaluate TFT & Anomaly Models
    # ====================================================
    metrics = run_full_evaluation(tft_results, anomaly_details, regional_data, marl_results)

    # ====================================================
    # Step 8: Generate Visualizations
    # ====================================================
    print("\n📈 STEP 8: Generating Visualizations")
    print("-" * 40)

    # Plot existing graphics
    plot_traffic_predictions(
        {name: tft_results[name]["predictions"] for name in REGION_NAMES},
        {name: tft_results[name]["actual"] for name in REGION_NAMES}
    )
    plot_scaling_decisions(all_scaling_history["rl"])
    plot_cost_vs_performance(
        marl_results["costs_history"],
        marl_results["episode_rewards"]
    )
    
    workload_for_plot = {}
    anomaly_for_plot = {}
    for name in REGION_NAMES:
        workload = regional_data[name][TRAFFIC_COLUMN].values
        workload_for_plot[name] = workload
        full_flags = np.zeros(len(workload))
        flags = anomaly_details[name]["flags"]
        full_flags[:len(flags)] = flags
        anomaly_for_plot[name] = full_flags

    plot_anomaly_timeline(workload_for_plot, anomaly_for_plot)
    plot_global_load_distribution(all_scaling_history["rl"])
    plot_error_distribution(
        {name: tft_results[name]["predictions"] for name in REGION_NAMES},
        {name: tft_results[name]["actual"] for name in REGION_NAMES}
    )
    plot_server_utilization(all_scaling_history["rl"])
    
    # Generate new baseline comparisons
    from visualization.plots import plot_baseline_comparison, plot_baseline_timeline
    plot_baseline_comparison(all_results)
    plot_baseline_timeline(all_scaling_history)

    # ====================================================
    # Step 9: Print Final Summary and Comparison
    # ====================================================
    print("\n" + "=" * 60)
    print("  ✅ Pipeline Complete — Methods Comparison")
    print("=" * 60)
    
    print(f"  {'Method':<12} | {'Overload (%)':<15} | {'Utilization (%)':<15} | {'Cost ($)':<12} | {'Reward':<10}")
    print(f"  {'-'*75}")
    
    data_len = len(predicted_workload["US"])
    
    for mode in MODES:
        res = all_results[mode]
        # Calculate custom metrics from scaling history
        hist = all_scaling_history[mode]
        total_overload_rate = 0.0
        total_utilization = 0.0
        
        # Pull global cost directly
        g_cost = res.get("total_cost", 0.0)
        
        # Calculate global utilization and overload rate accurately
        total_overloads = res.get("total_overload_events", 0)
        overload_pct = (total_overloads / (len(REGION_NAMES) * data_len)) * 100
        
        load_ratios = []
        for name in REGION_NAMES:
            srv = np.array(hist[name]["servers"])
            trf = np.array(hist[name]["traffic"])
            cap = srv * ENV_CONFIG["server_capacity"]
            # Avoid divide by zero
            cap = np.maximum(cap, 1)
            ratio = np.clip(trf / cap, 0.0, 1.0)
            load_ratios.extend(ratio.tolist())
            
        utilization_pct = np.mean(load_ratios) * 100 if load_ratios else 0.0
        
        # Only RL has a formal reward function recorded intrinsically
        reward_val = "N/A"
        if mode == "rl":
            avg_rew = []
            for name in REGION_NAMES:
                avg_rew.append(np.mean(marl_results["episode_rewards"][name]))
            reward_val = f"{np.mean(avg_rew):.2f}"
            
        print(f"  {mode.upper():<12} | {overload_pct:<15.2f} | {utilization_pct:<15.2f} | ${g_cost:<11.2f} | {reward_val:<10}")

    print("\n  📁 Outputs saved to: outputs/")
    print("=" * 60)

if __name__ == "__main__":
    main()
