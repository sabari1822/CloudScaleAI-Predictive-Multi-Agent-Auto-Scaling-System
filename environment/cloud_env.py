import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENV_CONFIG, REWARD_WEIGHTS, REGIONS
from utils.pricing import get_cost_penalty, calculate_server_cost


class CloudRegionEnv:
    def __init__(self, region_name, region_config=None):
        self.region_name = region_name
        self.config = region_config or REGIONS.get(region_name, REGIONS["US"])

        # Server config
        self.min_servers = self.config["min_servers"]
        self.max_servers = self.config["max_servers"]
        self.current_servers = self.config["initial_servers"]

        # Env params
        self.server_capacity = ENV_CONFIG["server_capacity"]
        self.overload_threshold = ENV_CONFIG["overload_threshold"]
        self.scale_step = ENV_CONFIG["scale_step"]
        self.emergency_scale_step = ENV_CONFIG["emergency_scale_step"]

        # State
        self.current_traffic = 0.0
        self.anomaly_flag = 0
        self.prediction_confidence = 1.0

        # Metrics
        self.total_cost = 0.0
        self.total_latency = 0.0
        self.step_count = 0
        self.overload_count = 0

    def reset(self):
        self.current_servers = self.config["initial_servers"]
        self.current_traffic = 0.0
        self.anomaly_flag = 0
        self.prediction_confidence = 1.0
        self.total_cost = 0.0
        self.total_latency = 0.0
        self.step_count = 0
        self.overload_count = 0

        return self._get_state()

    def step(self, action, traffic, anomaly_flag=0, confidence=1.0):
        self.step_count += 1
        self.current_traffic = traffic
        self.anomaly_flag = anomaly_flag
        self.prediction_confidence = confidence

        prev_servers = self.current_servers

        # ================= ACTION =================
        if action == 0:
            self.current_servers = max(
                self.min_servers,
                self.current_servers - self.scale_step
            )
        elif action == 2:
            self.current_servers = min(
                self.max_servers,
                self.current_servers + self.scale_step
            )
        elif action == 3:
            if anomaly_flag:
                self.current_servers = min(
                    self.max_servers,
                    self.current_servers + self.emergency_scale_step
                )

        # ================= METRICS =================
        total_capacity = self.current_servers * self.server_capacity

        load_ratio = traffic / max(total_capacity, 1)

        latency = self._calculate_latency(load_ratio)

        is_overloaded = load_ratio > self.overload_threshold
        if is_overloaded:
            self.overload_count += 1

        cost_info = calculate_server_cost(self.current_servers, traffic)
        step_cost = cost_info["total_cost"]

        self.total_cost += step_cost
        self.total_latency += latency

        # ================= REWARD =================
        reward = self._calculate_reward(
            load_ratio, latency, step_cost, is_overloaded, confidence
        )

        info = {
            "region": self.region_name,
            "servers": self.current_servers,
            "prev_servers": prev_servers,
            "traffic": traffic,
            "load_ratio": load_ratio,
            "latency": latency,
            "cost": step_cost,
            "tier": cost_info["tier_name"],
            "is_overloaded": is_overloaded,
            "anomaly": anomaly_flag,
            "action": action,
        }

        return self._get_state(), reward, False, info

    # ====================================================
    # 🔥 FIXED STATE FUNCTION (MOST IMPORTANT CHANGE)
    # ====================================================
    def _get_state(self):
        total_capacity = self.current_servers * self.server_capacity

        # USE CURRENT CAPACITY (NOT MAX)
        load_ratio = self.current_traffic / max(total_capacity, 1)

        # Clip for stability
        load_ratio = np.clip(load_ratio, 0.0, 2.0)

        servers_norm = self.current_servers / self.max_servers

        return np.array([
            load_ratio,
            servers_norm,
            float(self.anomaly_flag),
            self.prediction_confidence,
        ], dtype=np.float32)

    # ====================================================
    def _calculate_latency(self, load_ratio):
        base = ENV_CONFIG["latency_base_ms"]
        per_load = ENV_CONFIG["latency_per_load"]

        if load_ratio <= 0.5:
            latency = base + per_load * load_ratio
        elif load_ratio <= 1.0:
            latency = base + per_load * load_ratio * 2
        else:
            latency = base + per_load * (load_ratio ** 2) * 3

        return latency

    # ====================================================
    def _calculate_reward(self, load_ratio, latency, cost,
                          is_overloaded, confidence):

        if 0.6 <= load_ratio <= 0.9:
            performance = 1.0
        elif 0.3 <= load_ratio < 0.6:
            performance = 0.3
        elif load_ratio < 0.3:
            performance = -0.5
        else:
            performance = -1.0 # Overloaded performance hit

        cost_penalty = get_cost_penalty(self.current_servers, self.current_traffic)

        overload_penalty = -5.0 if is_overloaded else 0.0

        uncertainty = 1.0 - confidence
        uncertainty_penalty = -uncertainty * 0.5

        reward = (
            REWARD_WEIGHTS["performance"] * performance
            - REWARD_WEIGHTS["cost_penalty"] * cost_penalty
            + REWARD_WEIGHTS["overload_penalty"] * overload_penalty
            + REWARD_WEIGHTS["uncertainty_penalty"] * uncertainty_penalty
        )

        return reward

    # ====================================================
    def get_metrics(self):
        avg_latency = self.total_latency / max(self.step_count, 1)

        return {
            "region": self.region_name,
            "total_cost": round(self.total_cost, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "overload_events": self.overload_count,
            "final_servers": self.current_servers,
            "steps": self.step_count,
        }