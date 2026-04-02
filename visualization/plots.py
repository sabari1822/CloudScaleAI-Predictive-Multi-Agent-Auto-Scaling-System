"""
=====================================================
 Visualization Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Generates comprehensive plots for analyzing the
 system's predictions, scaling decisions, costs,
 anomalies, and global load distribution.
=====================================================
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots

import matplotlib.pyplot as plt
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, PLOT_CONFIG, REGION_NAMES


def _setup_plot():
    """Configure matplotlib style for consistent visuals."""
    try:
        plt.style.use(PLOT_CONFIG["style"])
    except OSError:
        plt.style.use("seaborn-v0_8")
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_traffic_predictions(predictions_per_region, actual_per_region):
    """
    Plot actual vs predicted workload with confidence intervals
    for each cloud region.

    The shaded area represents the 80% confidence interval
    (10th to 90th percentile) from the Transformer model.

    Args:
        predictions_per_region: dict {region: {lower, median, upper}}
        actual_per_region: dict {region: actual_values}
    """
    _setup_plot()
    n_regions = len(predictions_per_region)
    fig, axes = plt.subplots(n_regions, 1, figsize=(14, 5 * n_regions))

    if n_regions == 1:
        axes = [axes]

    colors = PLOT_CONFIG["colors"]

    for idx, region_name in enumerate(predictions_per_region):
        ax = axes[idx]
        preds = predictions_per_region[region_name]
        actual = actual_per_region[region_name]

        # Limit to first 200 points for readability
        n = min(200, len(actual))

        # Plot actual workload
        ax.plot(range(n), actual[:n],
                label='Actual Workload', color=colors["actual"],
                linewidth=1.5, alpha=0.9)

        # Plot predicted workload (median)
        ax.plot(range(n), preds["median"][:n],
                label='Predicted Workload (Median)', color=colors["predicted"],
                linewidth=1.5, linestyle='--', alpha=0.9)

        # Plot confidence interval as shaded area
        ax.fill_between(range(n),
                        preds["lower"][:n],
                        preds["upper"][:n],
                        alpha=0.2, color=colors["confidence"],
                        label='80% Confidence Interval')

        ax.set_title(f'Region: {region_name} — Workload Prediction with Confidence Interval',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Workload')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "traffic_predictions.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_scaling_decisions(scaling_history):
    """
    Plot server allocation over time per region.
    Shows how each RL agent adjusts compute resources
    in response to traffic changes.

    Args:
        scaling_history: dict {region: {servers: [], traffic: [], actions: []}}
    """
    _setup_plot()
    colors = PLOT_CONFIG["colors"]
    n_regions = len(scaling_history)
    fig, axes = plt.subplots(n_regions, 1, figsize=(14, 4 * n_regions))

    if n_regions == 1:
        axes = [axes]

    for idx, region_name in enumerate(scaling_history):
        ax = axes[idx]
        data = scaling_history[region_name]
        steps = range(len(data["servers"]))

        # Plot server count on left y-axis
        color_region = colors.get(region_name, "#2196F3")
        ax.plot(steps, data["servers"],
                label=f'Servers ({region_name})',
                color=color_region, linewidth=2)
        ax.set_ylabel('Server Count', color=color_region, fontsize=11)
        ax.tick_params(axis='y', labelcolor=color_region)

        # Plot workload on right y-axis
        ax2 = ax.twinx()
        ax2.plot(steps, data["traffic"],
                 label='Workload', color='gray',
                 linewidth=1, alpha=0.5)
        ax2.set_ylabel('Workload', color='gray', fontsize=11)
        ax2.tick_params(axis='y', labelcolor='gray')

        ax.set_title(f'Region: {region_name} — Server Scaling vs Workload',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Time Steps')

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "scaling_decisions.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_cost_vs_performance(costs_history, episode_rewards):
    """
    Plot cost vs performance (reward) per region over training episodes.
    Shows the tradeoff between infrastructure cost and service quality.

    Args:
        costs_history: dict {region: [cost_per_episode]}
        episode_rewards: dict {region: [reward_per_episode]}
    """
    _setup_plot()
    colors = PLOT_CONFIG["colors"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Cost per episode
    ax1 = axes[0]
    for region_name in costs_history:
        color = colors.get(region_name, "#2196F3")
        window = 10
        costs = costs_history[region_name]
        if len(costs) >= window:
            smoothed = np.convolve(costs, np.ones(window)/window, mode='valid')
            ax1.plot(smoothed, label=region_name, color=color, linewidth=1.5)
        else:
            ax1.plot(costs, label=region_name, color=color, linewidth=1.5)

    ax1.set_title('Infrastructure Cost per Episode', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Cost ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: Rewards per episode
    ax2 = axes[1]
    for region_name in episode_rewards:
        color = colors.get(region_name, "#2196F3")
        window = 10
        rewards = episode_rewards[region_name]
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax2.plot(smoothed, label=region_name, color=color, linewidth=1.5)
        else:
            ax2.plot(rewards, label=region_name, color=color, linewidth=1.5)

    ax2.set_title('Agent Reward per Episode', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Total Reward')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cost_vs_performance.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_anomaly_timeline(traffic_per_region, anomaly_flags_per_region):
    """
    Plot traffic timeline with anomaly flags highlighted.
    Red markers indicate anomalous traffic points detected
    by the Isolation Forest.

    Args:
        traffic_per_region: dict {region: traffic_array}
        anomaly_flags_per_region: dict {region: flags_array}
    """
    _setup_plot()
    colors = PLOT_CONFIG["colors"]
    n_regions = len(traffic_per_region)
    fig, axes = plt.subplots(n_regions, 1, figsize=(14, 4 * n_regions))

    if n_regions == 1:
        axes = [axes]

    for idx, region_name in enumerate(traffic_per_region):
        ax = axes[idx]
        traffic = traffic_per_region[region_name]
        flags = anomaly_flags_per_region[region_name]

        n = min(500, len(traffic))
        t = traffic[:n]
        f = flags[:n]

        # Plot normal workload
        ax.plot(range(n), t, color=colors.get(region_name, "#2196F3"),
                linewidth=1, alpha=0.7, label='Workload')

        # Highlight anomaly points
        anomaly_idx = np.where(f == 1)[0]
        if len(anomaly_idx) > 0:
            ax.scatter(anomaly_idx, t[anomaly_idx],
                       color=colors["anomaly"], s=30, zorder=5,
                       label=f'Anomaly ({len(anomaly_idx)} points)',
                       marker='x', linewidths=2)

        ax.set_title(f'Region: {region_name} — Workload with Anomaly Detection',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Workload')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "anomaly_timeline.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_global_load_distribution(scaling_history):
    """
    Plot global load distribution across regions as a
    stacked area chart showing how traffic is shared.

    Args:
        scaling_history: dict {region: {servers: [], traffic: []}}
    """
    _setup_plot()
    colors = PLOT_CONFIG["colors"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Traffic distribution stacked area
    ax1 = axes[0]
    traffic_arrays = []
    labels = []

    for region_name in scaling_history:
        data = scaling_history[region_name]
        if len(data["traffic"]) > 0:
            traffic_arrays.append(data["traffic"])
            labels.append(region_name)

    if traffic_arrays:
        min_len = min(len(arr) for arr in traffic_arrays)
        traffic_arrays = [arr[:min_len] for arr in traffic_arrays]
        color_list = [colors.get(name, "#999") for name in labels]

        ax1.stackplot(range(min_len), *traffic_arrays,
                      labels=labels, colors=color_list, alpha=0.7)
        ax1.set_title('Global Workload Distribution', fontsize=13, fontweight='bold')
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Workload')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

    # Right: Server allocation bar chart (final snapshot)
    ax2 = axes[1]
    region_names_list = list(scaling_history.keys())
    server_counts = [
        scaling_history[name]["servers"][-1]
        if scaling_history[name]["servers"] else 0
        for name in region_names_list
    ]
    color_list = [colors.get(name, "#999") for name in region_names_list]

    bars = ax2.bar(region_names_list, server_counts, color=color_list, alpha=0.8)

    # Add value labels on bars
    for bar, count in zip(bars, server_counts):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 str(count), ha='center', va='bottom', fontweight='bold')

    ax2.set_title('Server Allocation by Region (Final)', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Region')
    ax2.set_ylabel('Server Count')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "global_load_distribution.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_error_distribution(predictions_per_region, actual_per_region):
    """
    Plot the distribution of prediction errors (Actual - Predicted)
    """
    _setup_plot()
    n_regions = len(predictions_per_region)
    fig, axes = plt.subplots(1, n_regions, figsize=(6 * n_regions, 5))

    if n_regions == 1:
        axes = [axes]

    colors = PLOT_CONFIG["colors"]

    for idx, region_name in enumerate(predictions_per_region):
        ax = axes[idx]
        preds = predictions_per_region[region_name]["median"]
        actual = actual_per_region[region_name]

        errors = np.array(actual) - np.array(preds)

        ax.hist(errors, bins=50, color=colors.get(region_name, "#2196F3"), alpha=0.7)
        ax.axvline(x=0, color='r', linestyle='--', alpha=0.8)

        ax.set_title(f'Region: {region_name} — Prediction Error', fontsize=12, fontweight='bold')
        ax.set_xlabel('Error (Actual - Predicted)')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "error_distribution.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_server_utilization(scaling_history):
    """
    Plot histogram of server utilization percentage per region.
    """
    from config import ENV_CONFIG
    _setup_plot()
    server_capacity = ENV_CONFIG["server_capacity"]

    n_regions = len(scaling_history)
    fig, axes = plt.subplots(1, n_regions, figsize=(6 * n_regions, 5))

    if n_regions == 1:
        axes = [axes]

    colors = PLOT_CONFIG["colors"]

    for idx, region_name in enumerate(scaling_history):
        ax = axes[idx]
        data = scaling_history[region_name]

        servers = np.array(data["servers"])
        traffic = np.array(data["traffic"])

        # Calculate utilization
        capacity = servers * server_capacity
        utilization = np.where(capacity > 0, traffic / capacity, 0)

        ax.hist(utilization, bins=40, color=colors.get(region_name, "#2196F3"), alpha=0.7)

        # Highlight overload threshold (>90%)
        overload_max = 1.0
        if len(utilization) > 0 and utilization.max() > 0.9:
            overload_max = max(1.0, utilization.max())
        ax.axvspan(0.9, overload_max, color='salmon', alpha=0.3, label='Overload Zone (>90%)')

        ax.set_title(f'Region: {region_name} — Server Utilization', fontsize=12, fontweight='bold')
        ax.set_xlabel('Utilization (ratio)')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "server_utilization.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_baseline_comparison(all_results):
    """
    Creates a bar chart comparing Overload Rate, Server Utilization, and Total Cost
    across the evaluated baselines (RL, Threshold, ML).
    """
    labels = [key.upper() for key in all_results.keys()]
    
    # Extract values
    costs = [res.get("total_cost", 0) for res in all_results.values()]
    overloads = [res.get("total_overload_events", 0) for res in all_results.values()]
    # Util requires recalculation or we can use the average from regions
    utils = []
    for res in all_results.values():
        val = res.get("avg_utilization", 0)
        utils.append(val * 100 if isinstance(val, float) else val)
        
    x = np.arange(len(labels))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Overloads on Left Y-axis
    rects1 = ax1.bar(x - width, overloads, width, label='Overload Events', color='#FF6B6B')
    ax1.set_ylabel('Overload Events', color='#FF6B6B', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#FF6B6B')

    # Costs on Twin Axis
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x, costs, width, label='Total Cost ($)', color='#4CAF50')
    ax2.set_ylabel('Total Cost ($)', color='#4CAF50', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#4CAF50')

    # Set x-ticks
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight='bold')
    ax1.set_title('Baseline Methods Comparison: Cost vs Overloads', fontsize=14, fontweight='bold', pad=20)

    # Legends
    lines, lbls = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, lbls + lbls2, loc='upper left')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "baseline_comparison.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")


def plot_baseline_timeline(all_scaling_history):
    """
    Creates a timeline plot of global active servers allocated by each baseline method.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = {"rl": "#9C27B0", "threshold": "#FF9800", "ml": "#2196F3"}
    
    for mode, hist in all_scaling_history.items():
        # Sum servers across all regions dynamically
        regions = list(hist.keys())
        length = len(hist[regions[0]]["servers"])
        global_servers = np.zeros(length)
        
        for region in regions:
            global_servers += np.array(hist[region]["servers"])
            
        # Downsample for readability if large
        plot_len = min(length, 1000)
        x = np.arange(plot_len)
        y = global_servers[-plot_len:]
        
        ax.plot(x, y, label=f"{mode.upper()} Servers", color=colors.get(mode, "gray"), linewidth=2, alpha=0.8)

    ax.set_title("Global Server Allocation Timeline (Last 1000 Steps)", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Total Active Servers")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "baseline_timeline.png")
    plt.savefig(path, dpi=PLOT_CONFIG["dpi"], bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {path}")

