"""
=====================================================
 Baseline Evaluator
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Evaluates baseline auto-scaling methods (Threshold, ML)
 across the same MultiRegionEnv to ensure an apples-to-
 apples comparison with the Multi-Agent RL system.
=====================================================
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.multi_region_env import MultiRegionEnv
from config import REGION_NAMES, REGIONS, ENV_CONFIG
from baselines.threshold_scaling import ThresholdScaler
from baselines.ml_scaling import MLScaler


def run_baseline(mode, predicted_workload, anomaly_flags_per_region, confidence_per_region, marl_system=None):
    """
    Runs a baseline auto-scaling method over the specified time range.
    
    Args:
        mode: String, either 'threshold' or 'ml'
        predicted_workload: dict mapping region_name to numpy array of predictions
        anomaly_flags_per_region: dict mapping region_name to numpy array of anomaly flags
        confidence_per_region: dict mapping region_name to numpy array of prediction confidence
        
    Returns:
        metrics: Dictionary containing aggregated performance metrics.
        scaling_history: Dictionary containing tracking data for plots.
    """
    print(f"[{mode.upper()} Baseline] Initializing evaluation...")
    env = MultiRegionEnv()
    
    # Initialize scalers for each region
    scalers = {}
    if mode != "rl":
        for name in REGION_NAMES:
            region_conf = REGIONS.get(name)
            if mode == "threshold":
                scalers[name] = ThresholdScaler(
                    min_servers=region_conf["min_servers"],
                    max_servers=region_conf["max_servers"],
                    scale_step=ENV_CONFIG["scale_step"],
                    server_capacity=ENV_CONFIG["server_capacity"]
                )
            elif mode == "ml":
                scalers[name] = MLScaler(
                    min_servers=region_conf["min_servers"],
                    max_servers=region_conf["max_servers"],
                    server_capacity=ENV_CONFIG["server_capacity"]
                )
    
    data_length = min(len(arr) for arr in predicted_workload.values())
    
    # Tracking variables
    scaling_history = {name: {"servers": [], "traffic": [], "actions": []} for name in REGION_NAMES}
    total_cost_per_region = {name: 0.0 for name in REGION_NAMES}
    total_reward_per_region = {name: 0.0 for name in REGION_NAMES}
    
    states = env.reset()
    
    # Run the simulation loop
    for t in range(data_length):
        current_workload = {name: float(predicted_workload[name][t]) for name in REGION_NAMES}
        current_anomaly = {name: int(anomaly_flags_per_region[name][t]) for name in REGION_NAMES}
        current_confidence = {name: float(confidence_per_region[name][t]) for name in REGION_NAMES}
        
        # 1. Determine target servers for each region based on logic
        if mode == "rl" and marl_system is not None:
            # Force evaluation mode (no exploration) if supported, or just use agent policy
            actions = marl_system.select_actions(states, current_anomaly, eval_mode=True)
        else:
            actions = {}
            target_servers = {}
            for name in REGION_NAMES:
                current_servers = env.envs[name].current_servers
                if mode == "threshold":
                    target_servers[name] = scalers[name].scale(current_workload[name], current_servers)
                elif mode == "ml":
                    target_servers[name] = scalers[name].scale(current_workload[name])
                    
                # Convert target server count to discrete action for the environment API
                # Actions: 0 = decrease, 1 = stay, 2 = increase, 3 = emergency
                if target_servers[name] > current_servers:
                    if current_anomaly[name] == 1 and (target_servers[name] - current_servers >= ENV_CONFIG["emergency_scale_step"]):
                        actions[name] = 3
                    else:
                        actions[name] = 2
                elif target_servers[name] < current_servers:
                    actions[name] = 0
                else:
                    actions[name] = 1
                
        # 2. Step the multi-region environment
        next_states, rewards, dones, infos = env.step(
            actions, current_workload, current_anomaly, current_confidence
        )
        states = next_states
        
        # 3. Track metrics
        for name in REGION_NAMES:
            scaling_history[name]["servers"].append(infos[name]["servers"])
            scaling_history[name]["traffic"].append(current_workload[name])
            scaling_history[name]["actions"].append(actions[name])
            total_cost_per_region[name] += infos[name]["cost"]
            total_reward_per_region[name] += rewards[name]

    # Calculate global metrics to match MARL output format
    global_total_cost = sum(total_cost_per_region.values())
    global_total_reward = sum(total_reward_per_region.values()) / (data_length * len(REGION_NAMES) + 1e-9)
    global_total_servers = sum(env.envs[name].current_servers for name in REGION_NAMES)
    
    per_region_metrics = {}
    total_overloads = 0
    total_load_ratio = 0.0
    
    for name in REGION_NAMES:
        region_env = env.envs[name]
        overloads = region_env.overload_count
        total_overloads += overloads
        
        # Calculate average utilization
        total_cap_history = np.array(scaling_history[name]["servers"]) * ENV_CONFIG["server_capacity"]
        workload_history = np.array(scaling_history[name]["traffic"])
        # Avoid division by zero
        safe_caps = np.maximum(total_cap_history, 1)
        load_ratios = np.clip(workload_history / safe_caps, 0.0, 1.0)
        avg_util = float(load_ratios.mean())
        total_load_ratio += avg_util
        
        per_region_metrics[name] = {
            "total_cost": total_cost_per_region[name],
            "overload_events": overloads,
            "final_servers": region_env.current_servers,
            "avg_reward": total_reward_per_region[name] / data_length,
            "avg_utilization": avg_util,
            "overload_rate_pct": (overloads / data_length) * 100,
            "cost_efficiency": total_cost_per_region[name] / max(workload_history.sum(), 1)
        }
        
    global_metrics = {
        "total_cost": global_total_cost,
        "total_servers": global_total_servers,
        "total_overload_events": total_overloads,
        "avg_reward": global_total_reward,
        "avg_utilization": total_load_ratio / len(REGION_NAMES),
        "avg_overload_rate": (total_overloads / (len(REGION_NAMES) * data_length)) * 100,
        "avg_cost_efficiency": per_region_metrics["US"]["cost_efficiency"], # Approx
        "per_region": per_region_metrics
    }

    return global_metrics, scaling_history
