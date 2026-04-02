"""
=====================================================
 Multi-Region Cloud Environment
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Coordinates multiple cloud regions (US, EU, Asia)
 for cooperative auto-scaling. Implements global
 load balancing by redistributing overflow workload
 between regions during overload events.
=====================================================
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import REGIONS, REGION_NAMES, ENV_CONFIG
from environment.cloud_env import CloudRegionEnv


class MultiRegionEnv:
    """
    Multi-region cloud environment that wraps individual
    region environments and adds global load balancing.

    Manages 3 regions: US, EU, Asia — each with their own
    RL agent, workload patterns, and server pools.

    Features:
      - Coordinated step/reset across all regions
      - Global load balancing during overload events
      - Inter-region workload redistribution
      - Aggregated global metrics
    """

    def __init__(self, region_names=None):
        """
        Initialize multi-region environment.

        Args:
            region_names: List of region names (defaults to config)
        """
        self.region_names = region_names or REGION_NAMES

        # Create one environment per cloud region
        self.envs = {}
        for name in self.region_names:
            self.envs[name] = CloudRegionEnv(name, REGIONS.get(name))
            print(f"[MultiRegionEnv] Created region: {name} "
                  f"(servers: {REGIONS[name]['initial_servers']}-{REGIONS[name]['max_servers']})")

        # Global metrics
        self.global_step_count = 0

    def reset(self):
        """
        Reset all region environments.

        Returns:
            dict mapping region_name to initial state arrays
        """
        states = {}
        for name in self.region_names:
            states[name] = self.envs[name].reset()

        self.global_step_count = 0
        return states

    def step(self, actions, workload_per_region, anomaly_flags, confidences):
        """
        Execute one coordinated step across all regions.

        1. Apply load balancing if any region is overloaded
        2. Step each region environment with its action
        3. Aggregate results

        Args:
            actions: dict mapping region_name to action (int)
            workload_per_region: dict mapping region_name to workload (float)
            anomaly_flags: dict mapping region_name to flag (0/1)
            confidences: dict mapping region_name to confidence (0-1)

        Returns:
            states: dict of next states per region
            rewards: dict of rewards per region
            dones: dict of done flags per region
            infos: dict of info dicts per region
        """
        self.global_step_count += 1

        # ====================================================
        # Global Load Balancing
        # ====================================================
        # Redistribute workload from overloaded regions to
        # regions with spare capacity
        balanced_workload = self._balance_load(workload_per_region)

        # ====================================================
        # Step each region environment
        # ====================================================
        states = {}
        rewards = {}
        dones = {}
        infos = {}

        for name in self.region_names:
            state, reward, done, info = self.envs[name].step(
                action=actions[name],
                traffic=balanced_workload[name],
                anomaly_flag=anomaly_flags.get(name, 0),
                confidence=confidences.get(name, 1.0)
            )
            states[name] = state
            rewards[name] = reward
            dones[name] = done
            infos[name] = info

        return states, rewards, dones, infos

    def _balance_load(self, workload_per_region):
        """
        Global load balancing: redistribute excess workload
        from overloaded regions to those with spare capacity.

        This simulates real-world global load balancers that
        redirect traffic across data centers.

        Args:
            workload_per_region: dict of workload per region

        Returns:
            dict of balanced workload per region
        """
        balanced = dict(workload_per_region)

        # Calculate capacity utilization per region
        utilization = {}
        spare_capacity = {}

        for name in self.region_names:
            env = self.envs[name]
            capacity = env.current_servers * env.server_capacity
            util = workload_per_region[name] / capacity if capacity > 0 else float('inf')
            utilization[name] = util

            if util < ENV_CONFIG["overload_threshold"]:
                # Region has spare capacity
                spare = capacity * ENV_CONFIG["overload_threshold"] - workload_per_region[name]
                spare_capacity[name] = max(spare, 0)
            else:
                spare_capacity[name] = 0

        # Find overloaded regions and redistribute
        total_spare = sum(spare_capacity.values())

        for name in self.region_names:
            if utilization[name] > ENV_CONFIG["overload_threshold"] and total_spare > 0:
                # Calculate overflow workload
                capacity = self.envs[name].current_servers * self.envs[name].server_capacity
                overflow = workload_per_region[name] - capacity * ENV_CONFIG["overload_threshold"]

                if overflow > 0:
                    # Redistribute overflow proportionally to spare capacity
                    redistributable = min(overflow, total_spare) * 0.3  # 30% redistribution
                    balanced[name] -= redistributable

                    # Distribute to regions with spare capacity
                    for other_name in self.region_names:
                        if other_name != name and spare_capacity[other_name] > 0:
                            share = redistributable * (
                                spare_capacity[other_name] / total_spare
                            )
                            balanced[other_name] += share

        return balanced

    def get_global_metrics(self):
        """
        Aggregate metrics across all regions.

        Returns:
            dict with global and per-region metrics
        """
        per_region = {}
        total_cost = 0
        total_servers = 0
        total_overloads = 0

        for name in self.region_names:
            metrics = self.envs[name].get_metrics()
            per_region[name] = metrics
            total_cost += metrics["total_cost"]
            total_servers += metrics["final_servers"]
            total_overloads += metrics["overload_events"]

        return {
            "per_region": per_region,
            "total_cost": round(total_cost, 4),
            "total_servers": total_servers,
            "total_overload_events": total_overloads,
            "global_steps": self.global_step_count,
        }

    def get_server_counts(self):
        """
        Get current server count per region.

        Returns:
            dict mapping region_name to current server count
        """
        return {
            name: self.envs[name].current_servers
            for name in self.region_names
        }
