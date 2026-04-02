"""
=====================================================
 MARL Training Pipeline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Trains Multi-Agent Deep Q-Network agents cooperatively
 across 3 cloud regions. Each agent learns to scale
 servers optimally using predicted traffic, anomaly
 signals, and confidence intervals.
=====================================================
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MARL_CONFIG, REGION_NAMES, MODEL_DIR, ENV_CONFIG
)
from models.marl_agent import MARLSystem
from environment.multi_region_env import MultiRegionEnv


def train_marl(predicted_workload, anomaly_flags_per_region, confidence_per_region):
    """
    Train MARL agents cooperatively over many episodes.

    Each episode simulates a sequence of time steps where agents
    receive predicted workload, anomaly signals, and confidence
    values, then decide how to scale their server fleets.

    Args:
        predicted_workload: dict mapping region_name to workload predictions array
        anomaly_flags_per_region: dict mapping region_name to binary flags array
        confidence_per_region: dict mapping region_name to confidence values array

    Returns:
        dict with trained system, rewards history, scaling history, and metrics
    """
    print(f"\n{'='*55}")
    print(f"  Training Multi-Agent RL System")
    print(f"{'='*55}")

    # ====================================================
    # Initialize MARL system and multi-region environment
    # ====================================================
    marl_system = MARLSystem(REGION_NAMES)
    env = MultiRegionEnv(REGION_NAMES)

    num_episodes = MARL_CONFIG["num_episodes"]
    max_steps = MARL_CONFIG["max_steps_per_episode"]

    # ====================================================
    # Training history tracking
    # ====================================================
    rewards_history = {name: [] for name in REGION_NAMES}
    episode_rewards = {name: [] for name in REGION_NAMES}
    scaling_history = {name: {"servers": [], "traffic": [], "actions": []}
                       for name in REGION_NAMES}
    costs_history = {name: [] for name in REGION_NAMES}

    # Determine max time steps available from data
    data_length = min(
        len(arr) for arr in predicted_workload.values()
    )
    max_steps = min(max_steps, data_length)

    print(f"[Train-MARL] Episodes: {num_episodes}")
    print(f"[Train-MARL] Max steps/episode: {max_steps}")
    print(f"[Train-MARL] Agents: {REGION_NAMES}")

    # ====================================================
    # Training Loop
    # ====================================================
    for episode in range(num_episodes):
        # Reset all environments
        states = env.reset()
        ep_rewards = {name: 0.0 for name in REGION_NAMES}
        ep_cost = {name: 0.0 for name in REGION_NAMES}

        # Random starting index for each episode (data augmentation)
        start_idx = np.random.randint(0, max(1, data_length - max_steps))

        for step in range(max_steps):
            t = start_idx + step
            if t >= data_length:
                break

            # ====================================================
            # Get current workload, anomaly flags, and confidence
            # ====================================================
            current_workload = {
                name: float(predicted_workload[name][t])
                for name in REGION_NAMES
            }
            current_anomaly = {
                name: int(anomaly_flags_per_region[name][t])
                for name in REGION_NAMES
            }
            current_confidence = {
                name: float(confidence_per_region[name][t])
                for name in REGION_NAMES
            }

            # ====================================================
            # Agents select actions
            # ====================================================
            actions = marl_system.select_actions(states, current_anomaly)

            # ====================================================
            # Environment step
            # ====================================================
            next_states, rewards, dones, infos = env.step(
                actions, current_workload, current_anomaly, current_confidence
            )

            # ====================================================
            # Store experiences in shared replay buffer
            # ====================================================
            transitions = {}
            for name in REGION_NAMES:
                transitions[name] = (
                    states[name],
                    actions[name],
                    rewards[name],
                    next_states[name],
                    dones[name]
                )
                ep_rewards[name] += rewards[name]
                ep_cost[name] += infos[name]["cost"]

                # Track last episode scaling decisions for visualization
                if episode == num_episodes - 1:
                    scaling_history[name]["servers"].append(infos[name]["servers"])
                    scaling_history[name]["traffic"].append(float(current_workload[name]))
                    scaling_history[name]["actions"].append(actions[name])

            marl_system.store_experiences(transitions)

            # ====================================================
            # Train agents from shared replay buffer
            # ====================================================
            marl_system.train_agents()

            # Update states for next step
            states = next_states

        # ====================================================
        # End of episode: update exploration and targets
        # ====================================================
        marl_system.decay_all_epsilons()

        if (episode + 1) % MARL_CONFIG["target_update_freq"] == 0:
            marl_system.update_all_targets()

        # Log episode rewards
        for name in REGION_NAMES:
            episode_rewards[name].append(ep_rewards[name])
            costs_history[name].append(ep_cost[name])

        # Print progress
        if (episode + 1) % 20 == 0 or episode == 0:
            avg_rewards = {
                name: np.mean(episode_rewards[name][-20:])
                for name in REGION_NAMES
            }
            epsilon = list(marl_system.agents.values())[0].epsilon
            print(f"  Episode [{episode+1}/{num_episodes}] "
                  f"ε={epsilon:.3f} | Avg Rewards: "
                  + " | ".join(f"{name}: {avg_rewards[name]:.2f}" for name in REGION_NAMES))

    # ====================================================
    # Save trained models
    # ====================================================
    os.makedirs(MODEL_DIR, exist_ok=True)
    marl_system.save_all(MODEL_DIR)

    # Final metrics
    global_metrics = env.get_global_metrics()

    print(f"\n[Train-MARL] Training complete!")
    print(f"[Train-MARL] Final global metrics:")
    for name, metrics in global_metrics["per_region"].items():
        print(f"  {name}: Cost=${metrics['total_cost']:.2f}, "
              f"Overloads={metrics['overload_events']}, "
              f"Servers={metrics['final_servers']}")

    return {
        "marl_system": marl_system,
        "episode_rewards": episode_rewards,
        "scaling_history": scaling_history,
        "costs_history": costs_history,
        "global_metrics": global_metrics,
    }
