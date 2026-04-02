"""
=====================================================
 AWS Pricing Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Implements real AWS EC2 on-demand pricing tiers
 for cost calculation in the RL reward function.
 Prices are based on us-east-1 region rates.
=====================================================
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AWS_PRICING, REGIONS


# ====================================================
# AWS EC2 Instance Tiers with Real Pricing
# ====================================================
INSTANCE_TIERS = AWS_PRICING["tiers"]


def get_instance_tier(traffic_per_server):
    """
    Select the appropriate EC2 instance tier based on
    the traffic load each server needs to handle.
    """
    for tier in INSTANCE_TIERS:
        if traffic_per_server <= tier["capacity"]:
            return tier

    return INSTANCE_TIERS[-1]


def calculate_server_cost(num_servers, total_traffic, hours=1/60):
    """
    Calculate total infrastructure cost.
    """
    if num_servers <= 0:
        return {
            "total_cost": 0.0,
            "cost_per_server": 0.0,
            "tier_name": "none",
            "tier_capacity": 0,
        }

    traffic_per_server = total_traffic / num_servers
    tier = get_instance_tier(traffic_per_server)

    cost_per_server = tier["cost_per_hour"] * hours
    total_cost = cost_per_server * num_servers

    return {
        "total_cost": round(total_cost, 4),
        "cost_per_server": round(cost_per_server, 4),
        "tier_name": tier["name"],
        "tier_capacity": tier["capacity"],
    }


# ====================================================
# 🔥 FIXED COST PENALTY (CRITICAL FIX)
# ====================================================
def get_cost_penalty(num_servers, total_traffic):
    """
    Normalize cost penalty for RL reward function.
    """

    cost_info = calculate_server_cost(num_servers, total_traffic)

    # 🔥 FIX: use REAL max servers from config (not hardcoded 50)
    max_servers = max(region["max_servers"] for region in REGIONS.values())

    max_cost = INSTANCE_TIERS[-1]["cost_per_hour"] * max_servers

    penalty = cost_info["total_cost"] / max_cost if max_cost > 0 else 0

    return min(penalty, 1.0)


def get_pricing_summary():
    """
    Return formatted AWS pricing tiers.
    """
    summary = []
    for tier in INSTANCE_TIERS:
        summary.append(
            f"  {tier['name']:<15} | "
            f"Capacity: {tier['capacity']:>6} req | "
            f"Cost: ${tier['cost_per_hour']:.4f}/hr"
        )
    return summary