"""
=====================================================
 Evaluation Metrics Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Calculates performance metrics for all models:
   - Transformer: MAE, RMSE, MAPE, R-squared
   - Anomaly Detector: rate, score distribution, spike detection
   - MARL Agents: reward stats, utilization, cost efficiency
=====================================================
"""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ====================================================
# Transformer Forecast Metrics
# ====================================================

def calculate_mae(actual, predicted):
    """Mean Absolute Error: average of absolute differences."""
    return mean_absolute_error(actual, predicted)


def calculate_rmse(actual, predicted):
    """Root Mean Squared Error: penalises large errors more heavily."""
    return np.sqrt(mean_squared_error(actual, predicted))


def calculate_mape(actual, predicted):
    """
    Mean Absolute Percentage Error.
    Filters out near-zero actuals to avoid division-by-zero.
    """
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    # Only compute where actual is meaningfully > 0
    mask = actual > 1.0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def calculate_r2(actual, predicted):
    """R-squared (coefficient of determination)."""
    return r2_score(actual, predicted)


def evaluate_transformer(actual, predicted):
    """
    Compute all four forecast metrics at once.

    Args:
        actual:    1-D array of true traffic values
        predicted: 1-D array of model predictions (median quantile)

    Returns:
        dict with mae, rmse, mape, r2
    """
    return {
        "mae":  round(calculate_mae(actual, predicted), 2),
        "rmse": round(calculate_rmse(actual, predicted), 2),
        "mape": round(calculate_mape(actual, predicted), 2),
        "r2":   round(calculate_r2(actual, predicted), 4),
    }


# ====================================================
# Anomaly Detection Metrics
# ====================================================

def evaluate_anomaly_detector(traffic, flags, scores):
    """
    Evaluate anomaly detection quality.

    Args:
        traffic: 1-D array of raw traffic values
        flags:   1-D binary array (1 = anomaly, 0 = normal)
        scores:  1-D array of anomaly scores from Isolation Forest

    Returns:
        dict with anomaly statistics
    """
    total = len(flags)
    n_anomalies = int(flags.sum())
    anomaly_rate = round((n_anomalies / total) * 100, 2) if total > 0 else 0.0

    # Score distribution
    score_mean = float(np.mean(scores))
    score_std = float(np.std(scores))

    # How well does the detector catch extreme spikes?
    # Define "extreme spike" as traffic above the 95th percentile
    p95 = np.percentile(traffic, 95)
    extreme_mask = traffic > p95
    n_extreme = int(extreme_mask.sum())

    if n_extreme > 0:
        extreme_detected = int((flags[extreme_mask] == 1).sum())
        extreme_detection_rate = round((extreme_detected / n_extreme) * 100, 2)
    else:
        extreme_detected = 0
        extreme_detection_rate = 0.0

    # Mean traffic in anomaly vs normal class
    anomaly_traffic = traffic[flags == 1]
    normal_traffic = traffic[flags == 0]

    return {
        "total_points":            total,
        "anomalies_detected":      n_anomalies,
        "anomaly_rate_pct":        anomaly_rate,
        "score_mean":              round(score_mean, 4),
        "score_std":               round(score_std, 4),
        "extreme_spikes_total":    n_extreme,
        "extreme_spikes_detected": extreme_detected,
        "extreme_detection_rate":  extreme_detection_rate,
        "anomaly_mean_traffic":    round(float(anomaly_traffic.mean()), 0) if len(anomaly_traffic) > 0 else 0,
        "normal_mean_traffic":     round(float(normal_traffic.mean()), 0) if len(normal_traffic) > 0 else 0,
    }


# ====================================================
# Reinforcement Learning Metrics
# ====================================================

def evaluate_rl_agents(episode_rewards, scaling_history, costs_history):
    """
    Evaluate MARL agent performance.

    Args:
        episode_rewards:  dict {region: [reward_per_episode]}
        scaling_history:  dict {region: {servers:[], traffic:[], actions:[]}}
        costs_history:    dict {region: [cost_per_episode]}

    Returns:
        dict with per-region and global RL metrics
    """
    from config import ENV_CONFIG
    server_capacity = ENV_CONFIG["server_capacity"]

    per_region = {}

    for region_name in episode_rewards:
        rewards = np.array(episode_rewards[region_name])
        costs = np.array(costs_history[region_name])

        # Reward statistics
        avg_reward = float(np.mean(rewards))
        final_avg_reward = float(np.mean(rewards[-20:])) if len(rewards) >= 20 else avg_reward
        reward_improvement = float(rewards[-1] - rewards[0]) if len(rewards) > 1 else 0.0

        # Convergence: check if last 20 episodes are stable
        # (std of last 20 rewards < 20% of mean)
        if len(rewards) >= 20:
            tail = rewards[-20:]
            converged = bool(np.std(tail) < abs(np.mean(tail)) * 0.2) if np.mean(tail) != 0 else False
        else:
            converged = False

        # Server utilization & overload from last-episode scaling data
        servers_arr = np.array(scaling_history[region_name]["servers"]) if scaling_history[region_name]["servers"] else np.array([1])
        traffic_arr = np.array(scaling_history[region_name]["traffic"]) if scaling_history[region_name]["traffic"] else np.array([0])

        total_capacity = servers_arr * server_capacity
        utilization = np.where(total_capacity > 0, traffic_arr / total_capacity, 0.0)
        avg_utilization = float(np.mean(utilization))

        overloaded_steps = int((utilization > 0.9).sum())
        overload_rate = round((overloaded_steps / max(len(utilization), 1)) * 100, 2)

        # Cost efficiency = (avg reward) / (avg cost) — higher is better
        avg_cost = float(np.mean(costs)) if len(costs) > 0 else 1.0
        cost_efficiency = round(final_avg_reward / avg_cost, 4) if avg_cost > 0 else 0.0

        per_region[region_name] = {
            "avg_reward":         round(avg_reward, 2),
            "final_avg_reward":   round(final_avg_reward, 2),
            "reward_improvement": round(reward_improvement, 2),
            "converged":          converged,
            "avg_utilization":    round(avg_utilization, 4),
            "overload_rate_pct":  overload_rate,
            "avg_cost":           round(avg_cost, 4),
            "cost_efficiency":    cost_efficiency,
        }

    # Global aggregation
    global_metrics = {
        "avg_reward":        round(np.mean([m["avg_reward"]       for m in per_region.values()]), 2),
        "avg_utilization":   round(np.mean([m["avg_utilization"]  for m in per_region.values()]), 4),
        "avg_overload_rate": round(np.mean([m["overload_rate_pct"] for m in per_region.values()]), 2),
        "avg_cost_efficiency": round(np.mean([m["cost_efficiency"] for m in per_region.values()]), 4),
    }

    return {"per_region": per_region, "global": global_metrics}


# ====================================================
# Pretty Printer
# ====================================================

def print_performance_summary(tft_metrics, anomaly_metrics, rl_metrics):
    """
    Print a clear, formatted summary of all model metrics.
    """
    print("\n")
    print("=" * 60)
    print("  MODEL PERFORMANCE SUMMARY")
    print("=" * 60)

    # --- Transformer ---
    print("\n  TRANSFORMER FORECAST")
    print("  " + "-" * 40)
    for region, m in tft_metrics.items():
        print(f"\n  Region: {region}")
        print(f"    MAE  : {m['mae']:.0f}")
        print(f"    RMSE : {m['rmse']:.0f}")
        print(f"    MAPE : {m['mape']:.1f}%")
        print(f"    R2   : {m['r2']:.4f}")

    # Overall average
    avg_mae  = np.mean([m["mae"]  for m in tft_metrics.values()])
    avg_rmse = np.mean([m["rmse"] for m in tft_metrics.values()])
    avg_mape = np.mean([m["mape"] for m in tft_metrics.values()])
    avg_r2   = np.mean([m["r2"]   for m in tft_metrics.values()])
    print(f"\n  Overall (avg across regions)")
    print(f"    MAE  : {avg_mae:.0f}")
    print(f"    RMSE : {avg_rmse:.0f}")
    print(f"    MAPE : {avg_mape:.1f}%")
    print(f"    R2   : {avg_r2:.4f}")

    # --- Anomaly Detection ---
    print("\n  ANOMALY DETECTION")
    print("  " + "-" * 40)
    for region, m in anomaly_metrics.items():
        print(f"\n  Region: {region}")
        print(f"    Anomalies detected   : {m['anomalies_detected']}")
        print(f"    Anomaly rate         : {m['anomaly_rate_pct']}%")
        print(f"    Extreme spikes found : {m['extreme_spikes_detected']}/{m['extreme_spikes_total']}")
        print(f"    Extreme detect rate  : {m['extreme_detection_rate']}%")

    # --- RL Agents ---
    print("\n  REINFORCEMENT LEARNING")
    print("  " + "-" * 40)
    for region, m in rl_metrics["per_region"].items():
        print(f"\n  Region: {region}")
        print(f"    Average reward       : {m['avg_reward']:.2f}")
        print(f"    Final avg reward     : {m['final_avg_reward']:.2f}")
        print(f"    Converged            : {'Yes' if m['converged'] else 'No'}")
        print(f"    Server utilization   : {m['avg_utilization']*100:.1f}%")
        print(f"    Overload rate        : {m['overload_rate_pct']}%")
        print(f"    Cost efficiency      : {m['cost_efficiency']:.4f}")

    g = rl_metrics["global"]
    print(f"\n  Global RL Summary")
    print(f"    Average reward       : {g['avg_reward']:.2f}")
    print(f"    Server utilization   : {g['avg_utilization']*100:.1f}%")
    print(f"    Overload rate        : {g['avg_overload_rate']}%")
    print(f"    Cost efficiency      : {g['avg_cost_efficiency']:.4f}")

    print("\n" + "=" * 60)
