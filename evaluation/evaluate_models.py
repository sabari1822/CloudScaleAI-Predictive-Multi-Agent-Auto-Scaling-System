"""
=====================================================
 Model Evaluation Pipeline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Orchestrates evaluation of all three models and
 stores results for visualization and dashboard.
=====================================================
"""

import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import REGION_NAMES, OUTPUT_DIR, TRAFFIC_COLUMN
from evaluation.metrics import (
    evaluate_transformer,
    evaluate_anomaly_detector,
    evaluate_rl_agents,
    print_performance_summary,
)


def run_full_evaluation(tft_results, anomaly_details, regional_data,
                        marl_results):
    """
    Run evaluation for every model in the pipeline and
    return consolidated metrics.

    Args:
        tft_results:      dict {region: {predictions, actual, ...}}
        anomaly_details:  dict {region: {flags, scores, ...}}
        regional_data:    dict {region: DataFrame}
        marl_results:     dict from train_marl()

    Returns:
        dict with tft_metrics, anomaly_metrics, rl_metrics
    """
    print("\n" + "=" * 60)
    print("  Evaluating Model Performance")
    print("=" * 60)

    # ====================================================
    # 1. Transformer Forecast Evaluation
    # ====================================================
    tft_metrics = {}
    for region in REGION_NAMES:
        if region in tft_results:
            actual = tft_results[region]["actual"]
            predicted = tft_results[region]["predictions"]["median"]
            tft_metrics[region] = evaluate_transformer(actual, predicted)

    # ====================================================
    # 2. Anomaly Detection Evaluation
    # ====================================================
    anomaly_metrics = {}
    for region in REGION_NAMES:
        if region in anomaly_details and region in regional_data:
            traffic = regional_data[region][TRAFFIC_COLUMN].values
            flags = anomaly_details[region]["flags"]
            scores = anomaly_details[region]["scores"]
            anomaly_metrics[region] = evaluate_anomaly_detector(
                traffic, flags, scores
            )

    # ====================================================
    # 3. RL Agent Evaluation
    # ====================================================
    rl_metrics = evaluate_rl_agents(
        marl_results["episode_rewards"],
        marl_results["scaling_history"],
        marl_results["costs_history"],
    )

    # ====================================================
    # Print summary
    # ====================================================
    print_performance_summary(tft_metrics, anomaly_metrics, rl_metrics)

    # ====================================================
    # Persist metrics to JSON for the dashboard
    # ====================================================
    all_metrics = {
        "transformer": tft_metrics,
        "anomaly": anomaly_metrics,
        "rl": rl_metrics,
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\n[Eval] Metrics saved to: {metrics_path}")

    return all_metrics
